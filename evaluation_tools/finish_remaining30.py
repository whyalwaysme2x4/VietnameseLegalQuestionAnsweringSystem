"""Bounded task-level retries of the specifically authorized remaining30.

No successful output is resampled. No source/model/prompt/metric changes.
Auth/quota/other failures pause; only empty/length deferred cases are released.
"""
from __future__ import annotations
import argparse
import contextlib
import csv
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation_tools.checkpoint_runtime import RunLock,atomic_json,digest
from evaluation_tools.output_limit_defer import DeferredCases
from evaluation_tools.import_part2_checkpoint import MISSING
from evaluation_tools.retry_deferred_budgets import table_fingerprints

TASK=ROOT/'runs/finish_remaining30_20261214'
PHASES=[
 {'name':'part1','folder':ROOT/'runs/sonnet55_laptop_part1_222_20261214','db':'system_part1.sqlite3','positions':[153],
  'script':'evaluation_tools/retry_deferred_budgets.py','mode':'cross'},
 {'name':'part3','folder':ROOT/'runs/sonnet55_laptop_part3_250_20261214','db':'system_part3.sqlite3','positions':[711],
  'script':'evaluation_tools/laptop_sonnet250_part3.py','mode':'run'},
 {'name':'part2','folder':ROOT/'runs/sonnet55_part2_remaining28_laptop_20261214','db':'system_part2.sqlite3','positions':MISSING,
  'script':'evaluation_tools/laptop_sonnet_part2_imported.py','mode':'run'},
]
MAX_ATTEMPTS=3


def progress():
    parts={};completed_positions=set()
    for p in PHASES:
        path=p['folder']/'checkpoints'/p['db']
        with contextlib.closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
            keys={k for k, in db.execute('select key from samples where completed=1')}
        positions={int(k.split(':')[0])+1 for k in keys};completed_positions|=positions
        remaining=sorted(set(p['positions'])-positions)
        parts[p['name']]={'completed_in_part':len(keys),'requested_count':len(p['positions']),
                          'completed_requested':len(p['positions'])-len(remaining),'remaining_positions':remaining}
    remaining=sorted({n for p in PHASES for n in p['positions']}-completed_positions)
    return {'total_unique_completed':len(completed_positions),'total_dataset':722,'requested_total':30,
            'completed_of_requested30':30-len(remaining),'remaining_count':len(remaining),'remaining_positions':remaining,'parts':parts}


def write_status(state,**extra):
    value={'state':state,'pid':os.getpid(),'max_attempts_per_phase':MAX_ATTEMPTS,'updated_epoch':time.time(),**progress(),**extra}
    atomic_json(TASK/'status.json',value);return value


def busy(phase):
    for name in ['supervisor.lock','coordinator.lock']:
        try:
            with RunLock(phase['folder']/name):pass
        except RuntimeError:return True
    return False


def release_and_snapshot(phase,number):
    folder=phase['folder']
    with RunLock(folder/'supervisor.lock'),RunLock(folder/'coordinator.lock'):
        path=folder/'checkpoints'/phase['db'];registry=DeferredCases(folder,scope_from(path))
        with contextlib.closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
            assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
            records=dict(db.execute('select key,value from samples where completed=1'))
            remaining={n for n in phase['positions'] if not any(int(k.split(':')[0])+1==n for k in records)}
            targets={k:v for k,v in registry.data['items'].items() if v['status']=='deferred'}
            assert {v['position'] for v in targets.values()}==remaining
            assert all(v['reason'] in ['missing_or_empty_content','truncated_output'] for v in targets.values())
            archive=TASK/'attempts'/f'{phase["name"]}_attempt{number}_{time.time_ns()}';archive.mkdir(parents=True)
            before=table_fingerprints(db)
            with contextlib.closing(sqlite3.connect(archive/phase['db'])) as dest:
                db.backup(dest);assert table_fingerprints(dest)==before
            atomic_json(archive/'deferred_before.json',registry.data)
            registry.release();assert table_fingerprints(db)==before
            atomic_json(archive/'retry_receipt.json',{'phase':phase['name'],'attempt':number,'positions':sorted(remaining),
                        'completed_records_preserved':len(records),'completed_digest':digest(records),'tables_preserved':before,
                        'bounded_retry_of_empty_or_length_only':True,'same_model_prompt_budget_pipeline':True})
        for name in ['stop.json','quota_pause.json','failure.json','process_exit.json']:
            path=folder/name
            if path.exists():path.replace(archive/name)


def scope_from(path):
    with contextlib.closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        return json.loads(db.execute("select value from meta where key='partition'").fetchone()[0])


def launch(phase):
    folder=phase['folder']
    with RunLock(folder/'supervisor.lock'),(folder/'runner.stdout.log').open('a',encoding='utf-8') as out,(folder/'runner.stderr.log').open('a',encoding='utf-8') as err:
        p=subprocess.Popen([sys.executable,'-X','utf8','-X','faulthandler','-u',str(ROOT/phase['script']),phase['mode']],
            cwd=ROOT,env={**os.environ,'OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8'},stdout=out,stderr=err,
            creationflags=subprocess.CREATE_NO_WINDOW)
        atomic_json(folder/'launcher.json',{'pid':p.pid,'supervisor_pid':os.getpid(),'finish30_phase':phase['name'],'epoch':time.time()})
        while p.poll() is None:
            if (TASK/'stop.json').exists():atomic_json(folder/'stop.json',{'reason':'finish30_operator_stop'})
            write_status('running',phase=phase['name'])
            time.sleep(2)
        code=p.wait();atomic_json(folder/'process_exit.json',{'code':code,'finish30':True,'epoch':time.time()})
        return code


def supervise():
    TASK.mkdir(exist_ok=True)
    with RunLock(TASK/'controller.lock'):
        # Each initial attempt was explicitly started during this task before
        # the coordinator. Wait for those processes; do not launch duplicates.
        for phase in PHASES:
            while busy(phase):
                if (TASK/'stop.json').exists():
                    atomic_json(phase['folder']/'stop.json',{'reason':'finish30_operator_stop'})
                write_status('waiting_for_initial_phase',phase=phase['name']);time.sleep(2)
            if (TASK/'stop.json').exists():write_status('stopped');return
            failure=phase['folder']/'quota_pause.json'
            if failure.exists():write_status('paused_api_access',phase=phase['name']);return
            p=phase['folder']/'status.json'
            if p.exists() and json.loads(p.read_text())['state'] in ['paused_or_incomplete','interrupted']:
                write_status('paused_infrastructure',phase=phase['name']);return
        ledger_path=TASK/'attempt_counts.json'
        ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else {p['name']:1 for p in PHASES}
        atomic_json(ledger_path,ledger)
        for number in range(2,MAX_ATTEMPTS+1):
            if write_status('checking_remaining')['remaining_count']==0:break
            for phase in PHASES:
                if (TASK/'stop.json').exists():write_status('stopped');return
                remaining=progress()['parts'][phase['name']]['remaining_positions']
                if not remaining or ledger[phase['name']]>=number:continue
                release_and_snapshot(phase,number)
                ledger[phase['name']]=number;atomic_json(ledger_path,ledger)
                code=launch(phase)
                if code not in [0,76]:write_status('paused_infrastructure',phase=phase['name'],code=code);return
        final=write_status('completed' if progress()['remaining_count']==0 else 'finished_bounded_attempts')
        atomic_json(TASK/'completion.json',final)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['supervise','status','stop']);args=parser.parse_args()
    if args.mode=='status':print((TASK/'status.json').read_text())
    elif args.mode=='stop':atomic_json(TASK/'stop.json',{'reason':'operator_stop','epoch':time.time()})
    else:supervise()

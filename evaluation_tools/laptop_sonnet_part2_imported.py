"""Continue teammate CrossEncoder part2 (223–472) on this laptop.

Reuse calibrated part1 device/locks; new checkpoint, no old answers imported.
Only API budgets follow the current authorized Grader2048/Checker4096 policy.
Empty/length responses defer one sample; other infrastructure errors pause.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import contextlib
import ctypes
import gc
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation_tools import laptop_sonnet222 as laptop
from evaluation_tools import sonnet55_original_full as suite
from evaluation_tools.checkpoint_runtime import RunLock,atomic_json,atomic_bytes,file_hash
from evaluation_tools.parallel_runtime import NetworkGate,ACTIVE,available_memory,backup_checkpoints,dispatch
from evaluation_tools.system_runtime import SystemStore,SystemExecution,partition
from evaluation_tools.output_limit_defer import DeferredCases
from evaluation_tools.retry_deferred_budgets import BudgetExecution
from evaluation_tools.api_connection_retry import ConnectionRetry
from evaluation_tools import retry_deferred_budgets as budget_adapter
from evaluation_tools.import_part2_checkpoint import FOREIGN,FOREIGN_BUDGETS,prepare_import

RUN=ROOT/'runs/sonnet55_part2_remaining28_laptop_20261214'
FIRST,LAST,TOTAL,PART=223,472,250,2


def indices(scope):
    assert (scope['part'],scope['first'],scope['last'],scope['count'],scope['full_total'])==(PART,FIRST,LAST,TOTAL,722)
    return list(range(FIRST-1,LAST))


def configure_store(store,scope):
    # Calls are signed with the effective budgets by the tested shared adapter.
    for name in ('deferred_budget_targets','deferred_budget_empty_keys'):
        old=store.get(name)
        assert old is None or old==scope['keys'],'Changed retry/deferral scope'
        if old is None:
            with store.db:store.put(name,scope['keys'])


@contextlib.contextmanager
def power():
    old=None;changed=False
    if os.name=='nt':
        result=subprocess.run(['powercfg','/getactivescheme'],capture_output=True,text=True)
        found=re.search(r'[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}',result.stdout)
        old=found.group(0) if found else None
        if old:changed=subprocess.run(['powercfg','/setactive','SCHEME_MIN'],capture_output=True).returncode==0
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    atomic_json(RUN/'power_state.json',{'original_scheme':old,'temporary_high_performance':changed})
    try:yield
    finally:
        if os.name=='nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            if old and changed:subprocess.run(['powercfg','/setactive',old],capture_output=True)
        atomic_json(RUN/'power_restore.json',{'original_scheme':old,'restoration_requested':bool(old and changed)})


def score_completed(engine,base):
    import torch
    base.rerank_utils.model_finetune.model.to('cpu');gc.collect();torch.cuda.empty_cache()
    engine.module._make_embedder=lambda:base.embedding
    if len(engine.store.records())==TOTAL:
        report=engine.score_part();engine.bundle();return report
    old_cache=engine.module.CACHE
    try:
        engine.module.CACHE=RUN/'partial_scored_predictions.csv'
        report=engine.module.score(engine.module.pd.DataFrame(engine.ordered_records()))
        report['completion_metadata']={'completed':len(engine.store.records()),'planned':TOTAL,'first':FIRST,'last':LAST,
                                       'is_complete_part':False,'deferred_not_scored':True,'source_selection':'crossencoder_top5'}
        atomic_json(RUN/'partial_report.json',report);return report
    finally:engine.module.CACHE=old_cache


def run():
    RUN.mkdir(parents=True,exist_ok=True);suite.configure(RUN)
    budget_adapter.BUDGETS.clear();budget_adapter.BUDGETS.update(FOREIGN_BUDGETS)
    profile_path=RUN/'execution_profile.json'
    reference=laptop.RUN/'execution_profile.json'
    if not profile_path.exists():atomic_bytes(profile_path,reference.read_bytes())
    assert file_hash(profile_path)==file_hash(reference),'Changed calibrated laptop profile'
    profile=json.loads(profile_path.read_text(encoding='utf-8'))
    assert profile['calibration_script_sha256']==file_hash(ROOT/'evaluation_tools/laptop_sonnet222_calibrate.py')
    import torch
    torch.set_num_threads(profile['cpu_threads']);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    from source.core.config import Settings
    from source.generate.generate import Gemini_Generate
    from pyvi import ViTokenizer
    settings=Settings()
    assert settings.LLM_PROVIDER=='openai' and settings.OPENAI_MODEL=='claude-sonnet-5-5' and settings.OPENAI_API_KEY
    assert settings.OPENAI_BASE_URL.rstrip('/')=='https://api.shopaikey.com/v1'
    with contextlib.ExitStack() as stack:
        for path in [RUN/'coordinator.lock',laptop.RUN/'coordinator.lock',ROOT/'runs/sonnet55_union61_20261214/coordinator.lock',ROOT/'runs/sonnet55_laptop_part3_250_20261214/coordinator.lock',ROOT/'runs/sonnet55_part3_union55_20261214/coordinator.lock',
                     ROOT/'runs/sonnet55_deferred_budget_retry_20261214/coordinator.lock',suite.RUN/'coordinator.lock']:
            stack.enter_context(RunLock(path))
        for name in ['parallel_coordinator','planner','retrieval','system']:
            stack.enter_context(RunLock(ROOT/'runs/gpt6sol_20261211/checkpoints'/(name+'.lock')))
        stack.enter_context(power());stack.enter_context(laptop.tokenizer_guard(ViTokenizer))
        atomic_json(RUN/'source_audit.json',suite.native_audit());index=suite.ensure_index()
        identity=suite.lineage(ROOT,ROOT/'runs/gpt6sol_20261211',settings)
        with contextlib.closing(sqlite3.connect((laptop.RUN/'checkpoints/system_part1.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)) as db:
            baseline=json.loads(db.execute("select value from meta where key='identity'").fetchone()[0])['pipeline']
        for key in laptop.LINEAGE_FIELDS:assert identity.get(key)==baseline.get(key),f'Part1 scientific lineage differs: {key}'
        identity['part2_execution_policy']={'scope':'223-472','selection':'crossencoder_top5','union':False,
            'runner_sha256':file_hash(Path(__file__)),'profile_sha256':file_hash(profile_path),
            'helper_sha256':{name:file_hash(ROOT/'evaluation_tools'/name) for name in ['laptop_sonnet222.py','retry_deferred_budgets.py',
                'output_limit_defer.py','system_runtime.py','parallel_runtime.py','checkpoint_runtime.py','api_connection_retry.py']},
            'max_tokens':{'planner':2048,'expansion':8192,'grader':2048,'generator':16384,'checker':2048},
            'native_prompts_pipeline_metrics':True,'empty_and_length_response_action':'defer_sample',
            'import_source_sha256':file_hash(FOREIGN),'import_adapter_sha256':file_hash(ROOT/'evaluation_tools/import_part2_checkpoint.py'),'probe_sha256':file_hash(ROOT/'runs/finish_remaining30_20261214/part2_offline_replay_probe.json'),'connection_retry':'ConnectError/ConnectTimeout only;5,10,20,40,60s',
            'structured_outputs':False,'initial_workers':4,'maximum_workers':6,'target_rpm':32,'ceiling_per_60s':35}
        module=suite.module_for('system',RUN);scope=partition(module.DATASET,PART);allowed=indices(scope)
        atomic_json(RUN/'scope.json',scope)
        wrapped={'pipeline':identity,'stage':'system','dataset':file_hash(module.DATASET)}
        prepare_import(RUN/'checkpoints/system_part2.sqlite3',wrapped,scope)
        store=SystemStore(RUN/'checkpoints/system_part2.sqlite3',wrapped,scope)
        stack.callback(store.close);configure_store(store,scope)
        deferred=DeferredCases(RUN,scope);deferred.seed(store)
        gate=NetworkGate(RUN/'checkpoints/api_dispatch.sqlite3',target=32,ceiling=35,initial=4,maximum=6);stack.callback(gate.close)
        export_lock=threading.RLock()
        engine=SystemExecution(RUN,'system',module,identity,store=store,scope=scope,gate=gate,export_lock=export_lock,stop_on_quota=True)
        start=time.perf_counter();initial=len(store.records());active={};failures=[];base=None
        def status(state,**extra):
            count=len(store.records());elapsed=time.perf_counter()-start
            atomic_json(RUN/'status.json',{'state':state,'pid':os.getpid(),'completed':count,'total':TOTAL,'first':FIRST,'last':LAST,
                'model':settings.OPENAI_MODEL,'source_selection':'crossencoder_top5','max_sources':5,'updated_utc':suite.now(),
                'api_gate':gate.snapshot(),'memory':available_memory(),'active_positions':sorted(i+1 for i in active.values()),
                'completed_this_attempt':count-initial,'attempt_wall_seconds':elapsed,
                'throughput_per_hour':(count-initial)*3600/elapsed if elapsed else 0,
                'deferred_count':len(deferred.keys()),'deferred_positions':deferred.positions(),
                'eligible_remaining':TOTAL-count-len(deferred.keys()),**extra})
        try:
            pending=[i for i in allowed if engine.keys[i] not in store.records() and engine.keys[i] not in deferred.keys()]
            if not pending:
                assert set(scope['keys'])-set(store.records())==deferred.keys()
                status('completed' if len(store.records())==TOTAL else 'waiting_deferred');return 0 if len(store.records())==TOTAL else 76
            status('loading_shared_pipeline');base=module._build_orchestrator()
            connection=laptop.reuse_qdrant_connection(base.qdrant_utils.qdrant,True);stack.callback(connection.client.close)
            def local_event(info):
                e=ACTIVE.get()
                if e and e.current:atomic_json(RUN/'local_observations'/e.current[:6]/f'{time.time_ns()}.json',info)
            adapter=laptop.CrossExecution(base.rerank_utils.model_finetune,profile,torch,local_event)
            base.rerank_utils.model_finetune.predict=adapter.predict
            original_fusion=base.rerank_utils.reciprocal_rank_fusion
            def fusion(*args,**kwargs):
                value=original_fusion(*args,**kwargs);e=ACTIVE.get()
                if e and e.current:atomic_json(RUN/'retrieval_pools'/e.current[:6]/f'ordinal_{e.ordinal}.json',{'rrf_pool':value})
                return value
            base.rerank_utils.reciprocal_rank_fusion=fusion
            pipeline=laptop.LaptopPipeline(base);module._build_orchestrator=pipeline.clone;module._make_embedder=lambda:base.embedding
            def worker(i):
                m=suite.module_for('system',RUN);m._build_orchestrator=pipeline.clone
                e=BudgetExecution(RUN,'system',m,identity,store=store,scope=scope,gate=gate,export_lock=export_lock,stop_on_quota=True,deferred=deferred)
                began=time.perf_counter()
                try:e.predict(Gemini_Generate,indices=[i])
                finally:
                    atomic_json(RUN/'timings'/f'question_{i+1}_{time.time_ns()}.json',{'position':i+1,'wall_seconds':time.perf_counter()-began,
                        'fresh_calls':e.fresh,'replayed_calls':e.replayed,'completed':e.keys[i] in store.records()})
                    print(f'[part2-import] question={i+1} completed={len(store.records())}/{TOTAL} deferred={len(deferred.keys())}',flush=True)
            with suite.api_observer(RUN/'observations',settings),dispatch(Gemini_Generate,gate,retry_policy=ConnectionRetry(RUN)),concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                while pending or active:
                    if (RUN/'stop.json').exists():gate.stop('operator_stop')
                    for future in list(active):
                        if not future.done():continue
                        i=active.pop(future)
                        try:future.result()
                        except BaseException as exc:
                            failures.append({'position':i+1,'exception_class':type(exc).__name__,'deferred':engine.keys[i] in deferred.keys()})
                            if engine.keys[i] not in deferred.keys():gate.stop('worker_error')
                        if engine.keys[i] not in store.records() and engine.keys[i] not in deferred.keys():gate.stop('sample_incomplete')
                    memory=available_memory();pressure=memory['commit_gib']<1 or memory['physical_gib']<.35
                    limit=min(6,gate.snapshot()['in_flight_limit'])
                    while pending and len(active)<limit and not gate.halted.is_set() and not pressure:
                        i=pending.pop(0);active[pool.submit(worker,i)]=i
                    status('draining' if gate.halted.is_set() else ('memory_wait' if pressure else 'running'),queued=len(pending))
                    if not active and (not pending or gate.halted.is_set()):break
                    if not active and pressure:raise RuntimeError('Insufficient memory headroom')
                    time.sleep(1)
            engine.export();atomic_json(RUN/'scheduler_result.json',{'failures':failures,'unstarted':[i+1 for i in pending],'deferred_positions':deferred.positions()})
            if gate.halted.is_set():status('paused_or_incomplete');return 75
            assert set(scope['keys'])-set(store.records())==deferred.keys()
            if store.records():
                status('scoring');report=score_completed(engine,base)
                atomic_json(RUN/'completion_attempt.json',{'completed':len(store.records()),'total':TOTAL,'deferred':deferred.positions(),
                    'report':report,'index':index,'scope':scope,'finished_utc':suite.now()})
            status('completed' if len(store.records())==TOTAL else 'waiting_deferred')
            return 0 if len(store.records())==TOTAL else 76
        except BaseException as exc:
            gate.stop(type(exc).__name__);status('interrupted',exception_class=type(exc).__name__);raise
        finally:
            engine.export();backup_checkpoints(RUN,'part2_exit')


def supervise():
    RUN.mkdir(parents=True,exist_ok=True)
    with RunLock(RUN/'supervisor.lock'):
        with (RUN/'runner.stdout.log').open('a',encoding='utf-8') as out,(RUN/'runner.stderr.log').open('a',encoding='utf-8') as err:
            p=subprocess.Popen([sys.executable,'-X','utf8','-X','faulthandler','-u',str(Path(__file__)),'run'],cwd=ROOT,
                env={**os.environ,'OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8'},stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
            atomic_json(RUN/'launcher.json',{'pid':p.pid,'supervisor_pid':os.getpid(),'updated_utc':suite.now()})
            code=p.wait();atomic_json(RUN/'process_exit.json',{'code':code,'updated_utc':suite.now()})


def resume():
    with RunLock(RUN/'supervisor.lock'),RunLock(RUN/'coordinator.lock'):
        archive=RUN/'attempts'/('resume_'+str(time.time_ns()))
        for name in ['stop.json','quota_pause.json','failure.json']:
            p=RUN/name
            if p.exists():archive.mkdir(parents=True,exist_ok=True);p.replace(archive/name)
    supervise()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','supervise','resume','status','stop']);a=p.parse_args()
    if a.mode=='supervise':supervise()
    elif a.mode=='resume':resume()
    elif a.mode=='status':print((RUN/'status.json').read_text(encoding='utf-8'))
    elif a.mode=='stop':atomic_json(RUN/'stop.json',{'reason':'operator_stop','updated_utc':suite.now()})
    else:
        try:code=run()
        except BaseException as exc:
            atomic_json(RUN/'failure.json',{'exception_class':type(exc).__name__,'updated_utc':suite.now()});print('Stopped:',type(exc).__name__,flush=True);code=75
        sys.exit(code)

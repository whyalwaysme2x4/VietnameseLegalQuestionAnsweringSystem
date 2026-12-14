"""Authorized Union52 + nineteen unfinished Union cases, isolated checkpoints.

Preserve every paid response/local step; retain per-origin effective budgets.
Never import a completed CrossEncoder answer as a Union answer.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import contextlib
import csv
import gc
import json
import os
from pathlib import Path
import sqlite3
import sys
import threading
import time
import types

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation_tools import laptop_sonnet222 as laptop
from evaluation_tools import sonnet55_original_full as suite
from evaluation_tools.checkpoint_runtime import RunLock,atomic_json,digest,file_hash
from evaluation_tools.parallel_runtime import ACTIVE,NetworkGate,available_memory,dispatch,backup_checkpoints
from evaluation_tools.system_runtime import SystemStore
from evaluation_tools.output_limit_defer import DeferredCases
from evaluation_tools.retry_deferred_budgets import BudgetExecution
from evaluation_tools.union_sources import union_top5
from evaluation_tools.api_connection_retry import ConnectionRetry

RUN=ROOT/'runs/sonnet55_union_remaining20_20261214'
LOCAL=[37,54,59,65,69,71,94,117,122,161,162,176,189,493,585,717]
FOREIGN=[418,451,457]
POSITIONS=sorted(LOCAL+FOREIGN+[52])
FOREIGN_DB=Path('C:/Users/Admin/Downloads/LegalQA_Part2_223_472_Results/versions/06_union_retry_empty3_latest/diagnostics/checkpoints/system_part2.sqlite3')
LOCAL_BUDGETS={500:2048,600:4096}
FOREIGN_BUDGETS={800:2048,4096:8192,500:2048,8192:16384,600:2048}
TABLES={'samples':'key','sample_history':'key','calls':'sample','steps':'sample','events':'sample','errors':'sample'}


def source_for(n):
    if n==52:return None
    if n in FOREIGN:return FOREIGN_DB
    root='sonnet55_union61_20261214' if n<473 else 'sonnet55_part3_union55_20261214'
    return ROOT/'runs'/root/'cases'/f'question_{n}'/'checkpoints/system.sqlite3'


def bind_budget(engine,budgets):
    # Same tested bytecode/cache lookup, isolated constant dictionary per engine.
    # No mutation of shared globals while workers run concurrently.
    original=BudgetExecution.model_factory
    fn=types.FunctionType(original.__code__,{**original.__globals__,'BUDGETS':dict(budgets)},
                          original.__name__,original.__defaults__,original.__closure__)
    engine.model_factory=types.MethodType(fn,engine)


def filtered(db,key):
    return {t:db.execute(f'select * from {t} where {col}=? order by rowid',(key,)).fetchall() for t,col in TABLES.items()}


def compatible(old,new,foreign):
    for k in ['files','model_files','settings','options','python','git_index_manifest_sha256']:
        assert old.get(k)==new.get(k),f'Scientific lineage mismatch: {k}'
    differences={k:[old['packages'].get(k),new['packages'].get(k)] for k in set(old['packages'])|set(new['packages']) if old['packages'].get(k)!=new['packages'].get(k)}
    assert differences==({'torch':['2.7.0+cu128','2.7.0+cu118']} if foreign else {}),differences
    return differences


def build_stores(identity,dataset,stack,gate=None,module_factory=None):
    engines={};receipts=[]
    scope_all={'keys':[f'{n-1:06d}:{digest(dataset[n-1])}' for n in POSITIONS],
               'dataset_sha256':file_hash(ROOT/suite.DATA['system'])}
    deferred=DeferredCases(RUN,scope_all)
    for n in POSITIONS:
        folder=RUN/'cases'/f'question_{n}';folder.mkdir(parents=True,exist_ok=True)
        key=f'{n-1:06d}:{digest(dataset[n-1])}'
        scope={'schema':1,'part':0,'first':n,'last':n,'count':1,'full_total':722,
               'dataset_sha256':scope_all['dataset_sha256'],'keys':[key],'benchmark':'authorized_union_remaining20'}
        budgets=FOREIGN_BUDGETS if n in FOREIGN else LOCAL_BUDGETS
        pipeline={**identity,'union20_execution':{'runner_sha256':file_hash(Path(__file__)),
                  'positions':POSITIONS,'source_selection':'union_rrf5_cross5','max_sources':10,
                  'native_budget_map':{str(k):v for k,v in budgets.items()},'source_checkpoint':str(source_for(n)) if source_for(n) else None,
                  'profile_sha256':file_hash(laptop.RUN/'execution_profile.json'),'max_attempts':3}}
        wrapped={'pipeline':pipeline,'stage':'system','dataset':scope_all['dataset_sha256']}
        path=folder/'checkpoints/system.sqlite3';exists=path.exists()
        store=SystemStore(path,wrapped,scope);stack.callback(store.close)
        if not exists and (source:=source_for(n)):
            with contextlib.closing(sqlite3.connect(source.resolve().as_uri()+'?mode=ro',uri=True)) as db:
                assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
                old={k:json.loads(v) for k,v in db.execute('select key,value from meta')}
                differences=compatible(old['identity']['pipeline'],identity,n in FOREIGN)
                assert key in old['partition']['keys']
                data=filtered(db,key)
                assert not any(r[1] for r in data['samples']),'Do not rerun completed Union'
                receipt={'position':n,'source':str(source),'source_sha256':file_hash(source),
                         'preserved_tables':{t:digest(v) for t,v in data.items()},'package_differences':differences,
                         'budget_map_preserved':budgets,'migration_only_execution_identity':True}
                with store.db:
                    for table,rows in data.items():
                        if not rows:continue
                        assert [x[1] for x in db.execute(f'pragma table_info({table})')]==[x[1] for x in store.db.execute(f'pragma table_info({table})')]
                        store.db.executemany(f'insert into {table} values ({",".join("?" for _ in rows[0])})',rows)
                    store.put('import_source_identity',old['identity']);store.put('import_source_partition',old['partition'])
                    store.put('union20_import_receipt',receipt)
                assert filtered(store.db,key)==data
                atomic_json(folder/'import_receipt.json',receipt)
                receipts.append(receipt)
        with store.db:
            store.put('deferred_budget_targets',[key]);store.put('deferred_budget_empty_keys',[key])
        if gate is not None:
            module=module_factory(folder)
            engine=BudgetExecution(folder,'system',module,pipeline,store=store,scope=scope,gate=gate,
                export_lock=threading.RLock(),deferred=deferred,stop_on_quota=True)
            bind_budget(engine,budgets);engines[n]=engine
    if receipts:atomic_json(RUN/'import_receipts.json',receipts)
    return engines,deferred


def prepare():
    RUN.mkdir(exist_ok=True);suite.configure(RUN)
    from source.core.config import Settings
    setting=Settings()
    assert setting.LLM_PROVIDER=='openai' and setting.OPENAI_MODEL=='claude-sonnet-5-5' and setting.OPENAI_API_KEY
    assert setting.OPENAI_BASE_URL.rstrip('/')=='https://api.shopaikey.com/v1'
    atomic_json(RUN/'source_audit.json',suite.native_audit())
    identity=suite.lineage(ROOT,ROOT/'runs/gpt6sol_20261211',setting)
    with (ROOT/suite.DATA['system']).open(encoding='utf-8',newline='') as f:dataset=list(csv.DictReader(f))
    assert len(dataset)==722 and len(POSITIONS)==20
    manifest={'positions':POSITIONS,'new_union':[52],'continued_local':LOCAL,'continued_foreign':FOREIGN,
              'model':setting.OPENAI_MODEL,'selection':'union_rrf5_cross5','max_sources':10,
              'max_attempts':3,'no_successful_answer_resampling':True,'baseline_722_immutable':True,
              'dataset_sha256':file_hash(ROOT/suite.DATA['system'])}
    atomic_json(RUN/'manifest.json',manifest)
    return setting,identity,dataset


def run():
    settings,identity,dataset=prepare()
    import torch
    from source.generate.generate import Gemini_Generate
    from pyvi import ViTokenizer
    profile=json.loads((laptop.RUN/'execution_profile.json').read_text(encoding='utf-8'))
    torch.set_num_threads(profile['cpu_threads']);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    with contextlib.ExitStack() as stack:
        for folder in [RUN,laptop.RUN,ROOT/'runs/sonnet55_union61_20261214',ROOT/'runs/sonnet55_part3_union55_20261214',ROOT/'runs/sonnet55_laptop_part3_250_20261214',ROOT/'runs/sonnet55_part2_remaining28_laptop_20261214',suite.RUN]:
            stack.enter_context(RunLock(folder/'coordinator.lock'))
        stack.enter_context(laptop.tokenizer_guard(ViTokenizer))
        suite.ensure_index()
        (RUN/'checkpoints').mkdir(exist_ok=True)
        gate=NetworkGate(RUN/'checkpoints/api_dispatch.sqlite3',target=32,ceiling=35,initial=4,maximum=6);stack.callback(gate.close)
        engines,deferred=build_stores(identity,dataset,stack,gate,lambda f:suite.module_for('system',f))
        def records():
            return [{'position':n,'sample_key':key,'selection_method':'union_rrf5_cross5',**row}
                    for n,e in engines.items() for key,row in e.store.records().items()]
        active={};start=time.time()
        def status(state,**extra):
            rows=records()
            atomic_json(RUN/'status.json',{'state':state,'pid':os.getpid(),'completed':len(rows),'total':20,
                'completed_positions':[r['position'] for r in rows],'deferred_positions':deferred.positions(),
                'active_positions':sorted(active.values()),'model':settings.OPENAI_MODEL,'api_gate':gate.snapshot(),
                'elapsed_seconds':time.time()-start,'updated_utc':suite.now(),**extra})
            if rows:laptop_csv(RUN/'union_predictions.raw.csv',rows)
        status('loading_shared_pipeline')
        base=suite.module_for('system',RUN)._build_orchestrator()
        connection=laptop.reuse_qdrant_connection(base.qdrant_utils.qdrant,True);stack.callback(connection.client.close)
        def local_event(info):
            e=ACTIVE.get()
            if e and e.current:atomic_json(RUN/'local_observations'/e.current[:6]/f'{time.time_ns()}.json',info)
        adapter=laptop.CrossExecution(base.rerank_utils.model_finetune,profile,torch,local_event)
        base.rerank_utils.model_finetune.predict=adapter.predict
        original=base.rerank_utils.rerank_documents_finetune
        def selection(query,documents):
            cross=original(query,documents);result=union_top5(documents,cross);e=ACTIVE.get()
            atomic_json(RUN/'selection_receipts'/e.current[:6]/f'ordinal_{e.ordinal}.json',
                {'query':query,'rrf_pool':documents,'cross_top5':cross,'selected':result,'selected_count':len(result)})
            return result
        base.rerank_utils.rerank_documents_finetune=selection
        pipeline=laptop.LaptopPipeline(base)
        for e in engines.values():e.module._build_orchestrator=pipeline.clone
        counts_path=RUN/'attempt_counts.json'
        counts=json.loads(counts_path.read_text()) if counts_path.exists() else {}
        def worker(n):
            e=engines[n];began=time.perf_counter()
            try:e.predict(Gemini_Generate,indices=[n-1])
            finally:
                e.export()
                atomic_json(RUN/'timings'/f'{n}_{time.time_ns()}.json',{'position':n,'seconds':time.perf_counter()-began,'fresh_calls':e.fresh,'replayed_calls':e.replayed})
                print(f'[union20] question={n} completed={len(records())}/20 deferred={len(deferred.keys())}',flush=True)
        try:
            with suite.api_observer(RUN/'observations',settings),dispatch(Gemini_Generate,gate,retry_policy=ConnectionRetry(RUN)):
                for attempt in range(3):
                    pending=[n for n,e in engines.items() if not e.store.records() and counts.get(str(n),0)<3]
                    if not pending or gate.halted.is_set():break
                    if attempt or deferred.keys():
                        assert all(v['reason'] in ['missing_or_empty_content','truncated_output'] for v in deferred.data['items'].values() if v['status']=='deferred')
                        deferred.release()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                        while pending or active:
                            if (RUN/'stop.json').exists():gate.stop('operator_stop')
                            for future in list(active):
                                if not future.done():continue
                                n=active.pop(future);e=engines[n]
                                try:future.result()
                                except BaseException:
                                    if e.keys[n-1] not in deferred.keys():gate.stop('worker_error')
                                if not e.store.records() and e.keys[n-1] not in deferred.keys():gate.stop('sample_incomplete')
                            memory=available_memory()
                            pressure=memory['commit_gib']<1 or memory['physical_gib']<.35
                            while pending and not pressure and len(active)<min(6,gate.snapshot()['in_flight_limit']) and not gate.halted.is_set():
                                n=pending.pop(0);counts[str(n)]=counts.get(str(n),0)+1;atomic_json(counts_path,counts)
                                engines[n].had_error=False;active[pool.submit(worker,n)]=n
                            status('draining' if gate.halted.is_set() else ('memory_wait' if pressure else 'running'),attempt=attempt+1,queued=len(pending))
                            if not active and (not pending or gate.halted.is_set()):break
                            if not active and pressure:raise RuntimeError('Insufficient memory headroom')
                            time.sleep(1)
            rows=records()
            if rows:
                status('scoring')
                base.rerank_utils.model_finetune.model.to('cpu');gc.collect();torch.cuda.empty_cache()
                m=suite.module_for('system',RUN);m._make_embedder=lambda:base.embedding;m.CACHE=RUN/'union_predictions_scored.csv'
                report=m.score(m.pd.DataFrame(rows));atomic_json(RUN/'union_report.json',report)
            status('completed' if len(rows)==20 else ('paused' if gate.halted.is_set() else 'waiting_deferred'))
            return 0 if len(rows)==20 else 76
        finally:
            for e in engines.values():e.export();backup_checkpoints(e.run,'union20_exit')


def laptop_csv(path,rows):
    import io
    from evaluation_tools.checkpoint_runtime import atomic_bytes
    stream=io.StringIO(newline='');w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    atomic_bytes(path,stream.getvalue().encode('utf-8'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run','status']);a=p.parse_args()
    if a.mode=='prepare':
        _,identity,dataset=prepare()
        with contextlib.ExitStack() as stack:build_stores(identity,dataset,stack)
        print('Prepared20 isolated checkpoints; no API calls',flush=True)
    elif a.mode=='status':print((RUN/'status.json').read_text(encoding='utf-8'))
    else:
        try:sys.exit(run())
        except Exception as exc:
            atomic_json(RUN/'failure.json',{'exception_class':type(exc).__name__,'created_epoch':time.time()})
            print('Union20 stopped:',type(exc).__name__,flush=True);raise

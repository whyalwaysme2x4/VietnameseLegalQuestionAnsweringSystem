"""Bounded laptop execution of original Sonnet System part1, native logic intact."""
from __future__ import annotations
import argparse
import concurrent.futures
import contextlib
import copy
import csv
import ctypes
import functools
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

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation_tools import sonnet55_original_full as suite
from evaluation_tools.checkpoint_runtime import RunLock,atomic_json,atomic_bytes,digest,file_hash
from evaluation_tools.parallel_runtime import NetworkGate,ACTIVE,available_memory,backup_checkpoints,dispatch
from evaluation_tools.system_runtime import SystemStore,SystemExecution,SharedSystemPipeline,partition
from evaluation_tools.api_connection_retry import ConnectionRetry
from evaluation_tools.output_limit_defer import DeferredCases,DeferringSystemExecution,upgrade_identity as upgrade_defer_identity

RUN=ROOT/'runs/sonnet55_laptop_part1_222_20261214'
OLD=suite.RUN/'system/checkpoints/system.sqlite3'
LINEAGE_FIELDS=('files','model_files','settings','options','python','packages','git_index_manifest_sha256')


def migrate_existing(target,new_identity,scope,previous=OLD):
    """Copy only the canonical Sonnet run; verify lineage before changing metadata."""
    if target.exists() or not previous.exists():return
    old=sqlite3.connect(previous.resolve().as_uri()+'?mode=ro',uri=True)
    try:
        assert old.execute('pragma integrity_check').fetchone()[0]=='ok'
        meta={k:json.loads(v) for k,v in old.execute('select key,value from meta')}
        before=meta['identity'];a=before['pipeline'];b=new_identity['pipeline']
        assert before['stage']=='system' and a['settings']['OPENAI_MODEL']=='claude-sonnet-5-5'
        for name in LINEAGE_FIELDS:assert a.get(name)==b.get(name),f'Canonical checkpoint changed: {name}'
        assert before['dataset']==new_identity['dataset']==scope['dataset_sha256']
        allowed=set(scope['keys'])
        for table,col in [('samples','key'),('sample_history','key'),('calls','sample'),('steps','sample'),('events','sample'),('errors','sample')]:
            assert all(k in allowed for k, in old.execute(f'select distinct {col} from {table}')),table
        target.parent.mkdir(parents=True,exist_ok=True)
        temp=target.with_suffix('.migration_pending')
        assert not temp.exists(),'Inspect interrupted migration before continuing'
        new=sqlite3.connect(temp)
        try:
            old.backup(new)
            receipt={'source':str(previous.relative_to(ROOT)) if previous.is_relative_to(ROOT) else str(previous),
                'source_sha256':file_hash(previous),'source_identity_hash':digest(before),'target_identity_hash':digest(new_identity),
                'verified_fields':LINEAGE_FIELDS,'only_execution_policy_and_partition_changed':True,
                'completed_imported':old.execute('select count(*) from samples where completed=1').fetchone()[0],
                'calls_preserved':old.execute('select count(*) from calls where active=1').fetchone()[0],
                'partial_steps_preserved':True,'old_database_untouched':True,'imported_latency_is_previous_execution':True}
            with new:
                for k,v in [('identity',new_identity),('identity_hash',digest(new_identity)),('partition',scope),('execution_migration',receipt)]:
                    new.execute('insert or replace into meta(key,value) values (?,?)',(k,json.dumps(v,ensure_ascii=False,sort_keys=True)))
            assert new.execute('pragma integrity_check').fetchone()[0]=='ok'
        finally:new.close()
        temp.replace(target);atomic_json(target.parent/'migration_receipt.json',receipt)
    finally:old.close()


class CrossExecution:
    """Same native predict, adaptive microbatch/device only, never drop a pair."""
    def __init__(self,model,profile,torch,on_event=lambda x:None):
        self.model=model;self.original=model.predict;self.torch=torch;self.on_event=on_event
        self.preferred=profile['rerank_device'];self.batch=profile['rerank_batch'];self.device=self.preferred
        model.model.to(self.device)
    def predict(self,pairs,*args,**kwargs):
        try:return self._predict(pairs,*args,**kwargs)
        except BaseException:
            execution=ACTIVE.get()
            if execution is not None:execution.had_error=True;execution.gate.stop('local_rerank_error')
            raise
    def _predict(self,pairs,*args,**kwargs):
        batch=self.batch if self.device=='cuda' else 32
        used_cpu=False;started=time.perf_counter()
        while True:
            try:
                value=self.original(pairs,*args,**{**kwargs,'batch_size':batch})
                completed_device=self.device
                if used_cpu:self.restore_preferred()
                self.on_event({'pairs':len(pairs),'device':completed_device,'batch':batch,'seconds':time.perf_counter()-started,
                               'cpu_fallback':used_cpu})
                return value
            except self.torch.cuda.OutOfMemoryError:
                if self.device!='cuda':raise
                gc.collect();self.torch.cuda.empty_cache()
                if batch>1:
                    batch=max(1,batch//2);self.batch=min(self.batch,batch);self.on_event({'event':'oom_reduce_batch','batch':batch});continue
                self.model.model.to('cpu');self.device='cpu';used_cpu=True;batch=32
                gc.collect();self.torch.cuda.empty_cache()
                self.on_event({'event':'oom_cpu_fallback','pairs':len(pairs)})
    def restore_preferred(self):
        if self.device!=self.preferred:
            try:self.model.model.to(self.preferred);self.device=self.preferred
            except self.torch.cuda.OutOfMemoryError:self.model.model.to('cpu');self.device='cpu';self.torch.cuda.empty_cache()


class LaptopPipeline(SharedSystemPipeline):
    """CPU BERT uses a separate lock so it may overlap GPU retrieval."""
    def __init__(self,base):super().__init__(base);self.bert_lock=threading.Lock()
    def clone(self):
        orch=super().clone()
        @functools.wraps(self.base.extract_utils.predict)
        def extract(*args,**kwargs):
            execution=ACTIVE.get();assert execution is not None
            while not self.bert_lock.acquire(timeout=.25):execution.guard_pause()
            try:
                execution.guard_pause();value=self.base.extract_utils.predict(*args,**kwargs)
                if isinstance(value,str):
                    execution.had_error=True;execution.gate.stop('local_bert_error')
                    raise RuntimeError('Native BERT extraction failed')
                return value
            finally:self.bert_lock.release()
        orch.extract_utils.predict=extract
        return orch


def apply_signature_fix_identity(path,new_identity):
    """Audited runner-only fix; preserve every existing response and local step."""
    db=sqlite3.connect(path)
    try:
        old=json.loads(db.execute("select value from meta where key='identity'").fetchone()[0])
        if old==new_identity:return
        changes=RUN/'changes'
        allowed={file_hash(changes/name) for name in ['runner_before_signature_fix.py','runner_before_tokenizer_lock.py','runner_before_connection_cache.py']}
        old_hash=old['pipeline']['run_policy']['runner_sha256']
        assert old_hash in allowed
        expected=copy.deepcopy(old)
        expected['pipeline']['run_policy']['runner_sha256']=new_identity['pipeline']['run_policy']['runner_sha256']
        connection_upgrade=old_hash==file_hash(changes/'runner_before_connection_cache.py')
        if connection_upgrade:
            assert old['pipeline']['run_policy']['profile_sha256']==file_hash(changes/'profile_before_connection_cache.json')
            before_profile=json.loads((changes/'profile_before_connection_cache.json').read_text(encoding='utf-8'))
            after_profile=json.loads((RUN/'execution_profile.json').read_text(encoding='utf-8'))
            assert all(after_profile[k]==v for k,v in before_profile.items() if k!='question_workers')
            assert before_profile['question_workers']==4 and after_profile['question_workers']==6
            assert set(after_profile)-set(before_profile)=={'qdrant_connection_reuse','connection_probe_sha256','qdrant_ipv4_loopback'}
            assert after_profile['qdrant_connection_reuse']
            assert after_profile['qdrant_ipv4_loopback']
            assert after_profile['connection_probe_sha256']==file_hash(RUN/'calibration_connection.json')
            assert json.loads((RUN/'calibration_connection.json').read_text(encoding='utf-8'))['valid']
            expected['pipeline']['run_policy']['profile_sha256']=new_identity['pipeline']['run_policy']['profile_sha256']
        assert expected==new_identity,'Unrelated checkpoint identity change'
        ledger=sqlite3.connect(path.parent/'api_dispatch.sqlite3')
        try:
            attempts=ledger.execute('select count(*) from network_attempts').fetchone()[0]
            if not connection_upgrade:assert attempts==0
        finally:ledger.close()
        receipt={'reason':'Validated Qdrant IPv4 connection reuse and adaptive4to6 question concurrency; native search outputs unchanged' if connection_upgrade else 'Runner wrapper signature correction and shared PyVi tokenizer lock; native pipeline unchanged',
            'old_identity_hash':digest(old),'new_identity_hash':digest(new_identity),
            'only_runner_sha256_changed':not connection_upgrade,'execution_only_upgrade':True,
            'prior_http_attempts_preserved':attempts,'updated_utc':suite.now()}
        with db:
            for k,v in [('identity',new_identity),('identity_hash',digest(new_identity)),('signature_fix_upgrade',receipt)]:
                db.execute('insert or replace into meta(key,value) values (?,?)',(k,json.dumps(v,ensure_ascii=False,sort_keys=True)))
        atomic_json(path.parent/('connection_reuse_upgrade.json' if connection_upgrade else 'signature_fix_receipt.json'),receipt)
    finally:db.close()


@contextlib.contextmanager
def tokenizer_guard(module):
    original=module.tokenize;lock=threading.Lock()
    @functools.wraps(original)
    def tokenize(*args,**kwargs):
        with lock:return original(*args,**kwargs)
    module.tokenize=tokenize
    try:yield
    finally:module.tokenize=original


def reuse_qdrant_connection(vector,ipv4=False):
    original=vector.Open_Qdrant
    if ipv4:
        previous=vector.setting;vector.setting=copy.copy(previous)
        assert '://localhost:' in previous.URL_QDRANT_LOCAL
        vector.setting.URL_QDRANT_LOCAL=previous.URL_QDRANT_LOCAL.replace('://localhost:', '://127.0.0.1:')
        try:connection=original()
        finally:vector.setting=previous
    else:connection=original()
    @functools.wraps(original)
    def open_connection():return connection
    vector.Open_Qdrant=open_connection
    return connection


@contextlib.contextmanager
def power_context():
    old=None;changed=False
    if os.name=='nt':
        result=subprocess.run(['powercfg','/getactivescheme'],capture_output=True,text=True)
        match=re.search(r'[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}',result.stdout)
        old=match.group(0) if match else None
        if old:changed=subprocess.run(['powercfg','/setactive','SCHEME_MIN'],capture_output=True).returncode==0
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        atomic_json(RUN/'power_state.json',{'original_scheme':old,'high_performance_requested':changed,'temporary_sleep_prevention':True})
    try:yield
    finally:
        if os.name=='nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            if old and changed:subprocess.run(['powercfg','/setactive',old],capture_output=True)
            atomic_json(RUN/'power_restore.json',{'original_scheme':old,'restoration_requested':bool(old and changed),'updated_utc':suite.now()})


def run():
    RUN.mkdir(parents=True,exist_ok=True);suite.configure(RUN)
    profile=json.loads((RUN/'execution_profile.json').read_text(encoding='utf-8'))
    assert profile['calibration_script_sha256']==file_hash(ROOT/'evaluation_tools/laptop_sonnet222_calibrate.py')
    import torch
    torch.set_num_threads(profile['cpu_threads']);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    from source.core.config import Settings
    from source.generate.generate import Gemini_Generate
    settings=Settings();assert settings.LLM_PROVIDER=='openai' and settings.OPENAI_MODEL=='claude-sonnet-5-5' and settings.OPENAI_API_KEY
    assert settings.OPENAI_BASE_URL.rstrip('/')=='https://api.shopaikey.com/v1'
    with contextlib.ExitStack() as stack:
        for path in [RUN/'coordinator.lock',suite.RUN/'coordinator.lock']:
            stack.enter_context(RunLock(path))
        for name in ['parallel_coordinator','planner','retrieval','system']:
            stack.enter_context(RunLock(ROOT/'runs/gpt6sol_20261211/checkpoints'/(name+'.lock')))
        stack.enter_context(power_context())
        from pyvi import ViTokenizer
        stack.enter_context(tokenizer_guard(ViTokenizer))
        audit=suite.native_audit();assert digest(audit)==digest(json.loads((RUN/'source_audit.json').read_text(encoding='utf-8')))
        index=suite.ensure_index()
        identity=suite.lineage(ROOT,ROOT/'runs/gpt6sol_20261211',settings)
        identity['run_policy']={'scope':'native_system_part1_1_222','profile_sha256':file_hash(RUN/'execution_profile.json'),
            'runner_sha256':file_hash(Path(__file__)),'adapter_only_execution_changes':True,'original_prompts_metrics':True,
            'rerank_top5':True,'best_iteration_strict_greater':True,'structured_outputs':False,
            'defer_truncated_output':True,'defer_helper_sha256':file_hash(ROOT/'evaluation_tools/output_limit_defer.py')}
        module=suite.module_for('system',RUN);scope=partition(module.DATASET,1)
        wrapped={'pipeline':identity,'stage':'system','dataset':file_hash(module.DATASET)}
        dbpath=RUN/'checkpoints/system_part1.sqlite3';migrate_existing(dbpath,wrapped,scope)
        upgrade_defer_identity(dbpath,wrapped,RUN/'changes/runner_before_defer_length.py')
        apply_signature_fix_identity(dbpath,wrapped)
        store=SystemStore(dbpath,wrapped,scope);stack.callback(store.close)
        deferred=DeferredCases(RUN,scope);deferred.seed(store)
        gate=NetworkGate(RUN/'checkpoints/api_dispatch.sqlite3',target=32,ceiling=35,initial=4,maximum=6);stack.callback(gate.close)
        export_lock=threading.RLock()
        engine=SystemExecution(RUN,'system',module,identity,store=store,scope=scope,gate=gate,export_lock=export_lock,stop_on_quota=True)
        started=time.perf_counter();initial_count=len(store.records());active={};failures=[];pipeline=None
        def status(state,**extra):
            count=len(store.records());elapsed=time.perf_counter()-started
            atomic_json(RUN/'status.json',{'state':state,'pid':os.getpid(),'completed':count,'total':222,'first':1,'last':222,
                'model':settings.OPENAI_MODEL,'reranker':True,'updated_utc':suite.now(),'api_gate':gate.snapshot(),
                'memory':available_memory(),'active_positions':sorted(i+1 for i in active.values()),
                'completed_this_attempt':count-initial_count,'attempt_wall_seconds':elapsed,
                'throughput_per_hour':(count-initial_count)*3600/elapsed if elapsed else 0,
                'deferred_count':len(deferred.keys()),'deferred_positions':deferred.positions(),
                'eligible_remaining':222-count-len(deferred.keys()),
                'execution':{k:profile[k] for k in ['rerank_device','rerank_batch','cpu_threads','question_workers','bert_device']},**extra})
        def local_event(info):
            execution=ACTIVE.get()
            if execution and execution.current:
                atomic_json(RUN/'local_observations'/execution.current[:6]/f'{time.time_ns()}.json',info)
        try:
            pending=[i for i in range(222) if engine.keys[i] not in store.records() and engine.keys[i] not in deferred.keys()]
            if not pending and len(store.records())!=222:
                assert set(scope['keys'])-set(store.records())==deferred.keys()
                status('waiting_deferred');return 76
            status('loading_shared_pipeline')
            base=module._build_orchestrator()
            if profile.get('qdrant_connection_reuse'):
                connection=reuse_qdrant_connection(base.qdrant_utils.qdrant,profile.get('qdrant_ipv4_loopback',False))
                stack.callback(connection.client.close)
            adapter=CrossExecution(base.rerank_utils.model_finetune,profile,torch,local_event)
            base.rerank_utils.model_finetune.predict=adapter.predict
            original_fusion=base.rerank_utils.reciprocal_rank_fusion
            def fusion(*args,**kwargs):
                result=original_fusion(*args,**kwargs);execution=ACTIVE.get()
                if execution and execution.current:
                    atomic_json(RUN/'retrieval_pools'/execution.current[:6]/f'ordinal_{execution.ordinal}.json',
                                {'query_expansion_ordinal_end':execution.ordinal,'rrf_pool':result})
                return result
            base.rerank_utils.reciprocal_rank_fusion=fusion
            pipeline=LaptopPipeline(base);module._build_orchestrator=pipeline.clone;module._make_embedder=lambda:base.embedding
            def worker(i):
                m=suite.module_for('system',RUN);m._build_orchestrator=pipeline.clone
                e=DeferringSystemExecution(RUN,'system',m,identity,store=store,scope=scope,gate=gate,export_lock=export_lock,stop_on_quota=True,deferred=deferred)
                start=time.perf_counter()
                try:e.predict(Gemini_Generate,indices=[i])
                finally:
                    atomic_json(RUN/'timings'/f'question_{i+1}_{time.time_ns()}.json',{'position':i+1,'wall_seconds':time.perf_counter()-start,
                        'fresh_calls':e.fresh,'replayed_calls':e.replayed,'completed':e.keys[i] in store.records()})
            with suite.api_observer(RUN/'observations',settings),dispatch(Gemini_Generate,gate,retry_policy=ConnectionRetry(RUN)),concurrent.futures.ThreadPoolExecutor(max_workers=profile['question_workers']) as pool:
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
                    memory=available_memory();pressure=memory['commit_gib']<1.0 or memory['physical_gib']<.35
                    limit=min(profile['question_workers'],gate.snapshot()['in_flight_limit'])
                    while pending and len(active)<limit and not gate.halted.is_set() and not pressure:
                        i=pending.pop(0);active[pool.submit(worker,i)]=i
                    status('draining' if gate.halted.is_set() else ('memory_wait' if pressure else 'running'),queued=len(pending))
                    if not active and (not pending or gate.halted.is_set()):break
                    if not active and pressure:raise RuntimeError('Insufficient memory headroom after model load')
                    time.sleep(1)
            engine.export();atomic_json(RUN/'scheduler_result.json',{'failures':failures,'unstarted':[i+1 for i in pending],'deferred_positions':deferred.positions()})
            if gate.halted.is_set():status('paused_or_incomplete');return 75
            if len(store.records())!=222:
                if set(scope['keys'])-set(store.records())==deferred.keys():status('waiting_deferred');return 76
                status('paused_or_incomplete');return 75
            status('scoring');base.rerank_utils.model_finetune.model.to('cpu');gc.collect();torch.cuda.empty_cache()
            report=engine.score_part();engine.bundle();status('completed')
            atomic_json(RUN/'completion.json',{'scope':scope,'report':report,'index':index,'wall_seconds':time.perf_counter()-started,'finished_utc':suite.now()})
            return 0
        except BaseException as exc:
            gate.stop(type(exc).__name__);status('interrupted',exception_class=type(exc).__name__);raise
        finally:
            engine.export();backup_checkpoints(RUN,'laptop_exit')


def supervise():
    RUN.mkdir(parents=True,exist_ok=True)
    threads=str(json.loads((RUN/'execution_profile.json').read_text(encoding='utf-8'))['cpu_threads'])
    with (RUN/'runner.stdout.log').open('a',encoding='utf-8') as out,(RUN/'runner.stderr.log').open('a',encoding='utf-8') as err:
        proc=subprocess.Popen([sys.executable,'-X','utf8','-X','faulthandler','-u',str(Path(__file__)),'run'],cwd=ROOT,
            env={**os.environ,'OMP_NUM_THREADS':threads,'MKL_NUM_THREADS':threads},stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
        atomic_json(RUN/'launcher.json',{'pid':proc.pid,'supervisor_pid':os.getpid(),'updated_utc':suite.now()})
        code=proc.wait();atomic_json(RUN/'process_exit.json',{'code':code,'hex':hex(code&0xffffffff),'updated_utc':suite.now()})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['run','supervise','status','stop','retry-deferred']);args=parser.parse_args()
    if args.mode=='status':print((RUN/'status.json').read_text(encoding='utf-8'))
    elif args.mode=='stop':atomic_json(RUN/'stop.json',{'reason':'operator_stop','updated_utc':suite.now()})
    elif args.mode=='supervise':supervise()
    elif args.mode=='retry-deferred':
        with RunLock(RUN/'coordinator.lock'):
            DeferredCases(RUN,partition(ROOT/suite.DATA['system'],1)).release()
        supervise()
    else:
        try:code=run()
        except BaseException as exc:
            atomic_json(RUN/'failure.json',{'exception_class':type(exc).__name__,'updated_utc':suite.now()});print('Stopped:',type(exc).__name__,flush=True);code=75
        sys.exit(code)

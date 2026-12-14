"""Bounded System concurrency around unchanged original evaluation functions."""
from __future__ import annotations
import concurrent.futures
import contextlib
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import threading
import time
import uuid
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation_tools.original20_rerank_ab import audit,configure,module_for,scope_for
from evaluation_tools.checkpoint_runtime import RunLock,atomic_json,file_hash,lineage,digest
from evaluation_tools.parallel_runtime import ACTIVE,NetworkGate,available_memory,backup_checkpoints,dispatch
from evaluation_tools.system_runtime import SharedSystemPipeline,SystemStore,SystemExecution

RUN=ROOT/'runs/gpt62sol_default_parallel_pilot20_20261213'
FIRST,LAST,INITIAL,MAXIMUM=4,23,4,8


def make_scope(first=FIRST,last=LAST):
    rows,scope=scope_for()
    assert 1<=first<=last<=len(rows)
    keys=[f'{i:06d}:{digest(row)}' for i,row in enumerate(rows)]
    scope.update(first=first,last=last,count=last-first+1,keys=keys[first-1:last],
                 benchmark='original_system_gpt62sol_default_parallel_pilot')
    return scope


@contextlib.contextmanager
def observe_parallel_api(run,expected_model):
    """One process-wide observer; worker/sample isolation uses ContextVar."""
    import httpx
    sys.path.insert(0,str(ROOT/'runs/gpt6sol_20261211'))
    from observe_api_metadata import safe_identifier,numeric_usage,text_shape
    original=httpx.post

    def post(*args,**kwargs):
        execution=ACTIVE.get()
        assert execution is not None and execution.current is not None
        body=kwargs.get('json') or {}
        assert body.get('model')==expected_model
        assert 'reasoning_effort' not in body and 'thinking' not in body,'Default reasoning required'
        record={'sample_key':execution.current,'ordinal':execution.ordinal-1,
                'reasoning_effort_override_present':False,'thinking_override_present':False,
                'request':{k:body.get(k) for k in ['model','temperature','top_p','max_tokens','stream']},
                'headers_prompts_raw_reasoning_not_recorded':True}
        started=time.perf_counter();response=None
        try:
            response=original(*args,**kwargs)
            return response
        except BaseException as exc:
            record['transport_exception_class']=type(exc).__name__
            raise
        finally:
            try:
                record['http_seconds_including_gate_wait']=time.perf_counter()-started
                if response is not None:
                    record['http_status']=response.status_code
                    try:
                        value=response.json()
                        if isinstance(value,dict):
                            record['response_model']=safe_identifier(value.get('model'))
                            record['usage']=numeric_usage(value.get('usage'))
                            choices=value.get('choices')
                            if isinstance(choices,list) and choices and isinstance(choices[0],dict):
                                choice=choices[0];message=choice.get('message') or {}
                                record['finish_reason']=safe_identifier(choice.get('finish_reason'))
                                content=message.get('content') if isinstance(message,dict) else None
                                record['content']=text_shape(content)
                                if isinstance(content,str):
                                    try:
                                        parsed=json.loads(content)
                                        record['content_is_complete_json']=True
                                        if isinstance(parsed,dict):record['known_schema_fields_present']=[k for k in ['answer','key','0','1'] if k in parsed]
                                    except ValueError:record['content_is_complete_json']=False
                    except Exception as exc:record['metadata_error_class']=type(exc).__name__
                atomic_json(run/'observations'/record['sample_key'][:6]/f"call_{record['ordinal']:02d}_{uuid.uuid4().hex}.json",record)
            except Exception as exc:print('Metadata observation failure: '+type(exc).__name__,flush=True)

    httpx.post=post
    try:yield
    finally:httpx.post=original


def run_jobs(run,indices,worker,store,keys,gate,status,*,maximum=MAXIMUM,poll=.5,memory=available_memory):
    """At most8 question workers; API gate grows4->8 from observed service time."""
    pending=list(indices);active={};failures=[];peak=0
    with concurrent.futures.ThreadPoolExecutor(max_workers=maximum) as pool:
        try:
            while pending or active:
                if (run/'stop.json').exists() or (run/'quota_pause.json').exists():gate.stop('operator_or_quota_pause')
                for future in list(active):
                    if not future.done():continue
                    index=active.pop(future)
                    try:future.result()
                    except BaseException as exc:
                        failures.append({'position':index+1,'exception_class':type(exc).__name__})
                        gate.stop('worker_error')
                    if keys[index] not in store.records():gate.stop('sample_incomplete')
                try:mem=memory()
                except Exception:mem=None
                # Do not impose the old12GiB guard. Only drain rather than
                # launching more questions under critically low commit headroom.
                pressure=bool(mem and mem['commit_gib']<.5)
                if pressure and not active:gate.stop('critical_memory_pressure')
                limit=min(maximum,gate.snapshot()['in_flight_limit'])
                while pending and len(active)<limit and not gate.halted.is_set() and not pressure:
                    index=pending.pop(0);active[pool.submit(worker,index)]=index
                peak=max(peak,len(active))
                status('draining' if gate.halted.is_set() else 'running',
                       active_positions=sorted(i+1 for i in active.values()),
                       queued=len(pending),peak_active_questions=peak,memory=mem)
                if not active and (not pending or gate.halted.is_set()):break
                time.sleep(poll)
        except KeyboardInterrupt:
            gate.stop('operator_interrupt')
            atomic_json(run/'stop.json',{'reason':'operator_interrupt'})
            for future,index in active.items():
                try:future.result()
                except BaseException as exc:failures.append({'position':index+1,'exception_class':type(exc).__name__})
    return {'worker_errors':failures,'peak_active_questions':peak,'unstarted_positions':[i+1 for i in pending]}


def verify_previous_three(identity):
    previous=[]
    for folder in ['gpt62sol_shopaikey_first2_20261213','gpt62sol_shopaikey_case3_20261213']:
        path=ROOT/'runs'/folder/'completed_bundle.json'
        bundle=json.loads(path.read_text(encoding='utf-8'))
        old=bundle['pipeline_identity']
        for field in ['settings','files','model_files','packages','git_index_manifest_sha256']:
            assert old.get(field)==identity.get(field),('Previous3 identity differs',field)
        previous.extend(bundle['samples'])
    _,scope=scope_for()
    assert sorted(x['key'] for x in previous)==scope['keys'][:3]
    atomic_json(RUN/'previous3_verified.json',{'count':3,'positions':[1,2,3],
        'reasoning':'default; no API override','samples':previous,
        'not_imported_into_pilot_scope':True,'may_merge_later_only_with_lineage_checks':True})


def main():
    RUN.mkdir(parents=True,exist_ok=True);(RUN/'checkpoints').mkdir(exist_ok=True)
    atomic_json(RUN/'status.json',{'state':'preflight','pid':os.getpid(),'first':FIRST,'last':LAST,
        'total':LAST-FIRST+1,'model':'gpt-6.2-sol','reasoning_effort':'unspecified_default','reranker':False})
    configure(RUN)
    sys.path.insert(0,str(ROOT/'runs/gpt6sol_20261211'))
    from run_parallel_evals import ensure_qdrant
    os.environ['DB_PATH']=str(RUN/'system_chat_history.db')
    from source.core.config import Settings
    from source.generate.generate import Gemini_Generate
    settings=Settings()
    assert settings.LLM_PROVIDER=='openai' and settings.OPENAI_API_KEY
    assert settings.OPENAI_MODEL=='gpt-6.2-sol'
    assert settings.OPENAI_BASE_URL.rstrip('/')=='https://api.shopaikey.com/v1'
    atomic_json(RUN/'source_audit.json',audit());scope=make_scope()
    atomic_json(RUN/'scope.json',scope)
    with contextlib.ExitStack() as stack:
        for name in ['parallel_coordinator','planner','retrieval','system']:
            stack.enter_context(RunLock(ROOT/'runs/gpt6sol_20261211/checkpoints'/(name+'.lock')))
        stack.enter_context(RunLock(RUN/'coordinator.lock'))
        if (RUN/'stop.json').exists() or (RUN/'quota_pause.json').exists():raise RuntimeError('Inspect archived stop/pause marker before resume')
        ensure_qdrant();identity=lineage(ROOT,ROOT/'runs/gpt6sol_20261211',settings)
        verify_previous_three(identity)
        identity['runner_protocol']={'schema':1,'scope':scope,'reasoning_effort':'unspecified_default',
            'reranker':False,'api_initial':INITIAL,'api_maximum':MAXIMUM,'worker_maximum':MAXIMUM,
            'target_rpm':32,'ceiling_per_rolling_60s':35,'one_shared_model_set':True,
            'unchanged_native_metrics':True,'auto_continue_after23':False,
            'tools_sha256':{name:file_hash(ROOT/'evaluation_tools'/name) for name in [
                'system_parallel_pilot.py','system_runtime.py','parallel_runtime.py','retrieval_runtime.py','checkpoint_runtime.py']}}
        module=module_for('without_rerank',RUN)
        store=SystemStore(RUN/'checkpoints/system_part1.sqlite3',
            {'pipeline':identity,'stage':'system','dataset':file_hash(module.DATASET)},scope)
        gate=NetworkGate(RUN/'checkpoints/api_dispatch.sqlite3',target=32,ceiling=35,initial=INITIAL,maximum=MAXIMUM)
        export_lock=threading.RLock()
        engine=SystemExecution(RUN,'system',module,identity,store=store,scope=scope,gate=gate,
                               export_lock=export_lock,stop_on_quota=True)
        started=time.perf_counter();pipeline=None;attempt_id=uuid.uuid4().hex
        def status(state,**extra):
            atomic_json(RUN/'status.json',{'state':state,'pid':os.getpid(),
                'updated_utc':datetime.now(timezone.utc).isoformat(),'first':FIRST,'last':LAST,'total':scope['count'],
                'completed':len(store.records()),'model':settings.OPENAI_MODEL,'provider':'ShopAIKey',
                'reasoning_effort':'unspecified_default','reranker':False,'worker_maximum':MAXIMUM,
                'api_gate':gate.snapshot(),'elapsed_process_seconds':time.perf_counter()-started,
                'local_pipeline':pipeline.snapshot() if pipeline is not None else None,**extra})
        try:
            backup_checkpoints(RUN,'before_parallel_pilot')
            missing=[i for i in range(FIRST-1,LAST) if engine.keys[i] not in store.records()]
            result={'worker_errors':[],'peak_active_questions':0,'unstarted_positions':[]}
            inference_started=None;inference_started_unix=None
            if missing:
                status('loading_shared_pipeline')
                base=module._build_orchestrator();pipeline=SharedSystemPipeline(base)
                assert base.rerank_utils.__class__.__name__=='RRFOnly_Utils'
                def worker(index):
                    local_module=module_for('without_rerank',RUN);local_module._build_orchestrator=pipeline.clone
                    local_engine=SystemExecution(RUN,'system',local_module,identity,store=store,scope=scope,
                        gate=gate,export_lock=export_lock,stop_on_quota=True)
                    t=time.perf_counter()
                    try:local_engine.predict(Gemini_Generate,indices=[index])
                    finally:
                        atomic_json(RUN/'timings'/f'question_{index+1}_{uuid.uuid4().hex}.json',{
                            'position':index+1,'wall_seconds':time.perf_counter()-t,
                            'completed':local_engine.keys[index] in store.records(),
                            'fresh_api_calls':local_engine.fresh,'replayed_calls':local_engine.replayed,
                            'parallel_latency_includes_gate_and_local_queue_wait':True})
                inference_started=time.perf_counter();inference_started_unix=time.time()
                with dispatch(Gemini_Generate,gate),observe_parallel_api(RUN,settings.OPENAI_MODEL):
                    result=run_jobs(RUN,missing,worker,store,engine.keys,gate,status)
            atomic_json(RUN/'scheduler_result.json',result)
            timing={'attempt_id':attempt_id,'inference_started_unix':inference_started_unix,
                'inference_finished_unix':time.time(),
                'inference_wall_seconds':None if inference_started is None else time.perf_counter()-inference_started,
                'completed_this_attempt':len(store.records())-(scope['count']-len(missing)),
                'missing_at_start':len(missing),'process_wall_seconds_before_scoring':time.perf_counter()-started}
            atomic_json(RUN/'attempts'/f'timing_{attempt_id}.json',timing)
            atomic_json(RUN/'attempt_timing.json',timing)
            engine.export()
            if set(store.records())==set(scope['keys']):
                status('scoring')
                if pipeline is not None:module._make_embedder=lambda:pipeline.base.embedding
                engine.score_part();engine.bundle();status('completed')
                print('Completed pilot20 positions4-23; native metrics saved.',flush=True)
            else:status('paused_or_incomplete')
        except BaseException as exc:
            gate.stop(type(exc).__name__);status('interrupted',exception_class=type(exc).__name__)
            raise
        finally:
            try:
                engine.export();folder=backup_checkpoints(RUN,'parallel_pilot_exit')
                atomic_json(RUN/'checkpoint_exit_receipt.json',{'snapshot_folder':str(folder)})
            finally:store.close();gate.close()
    if json.loads((RUN/'status.json').read_text(encoding='utf-8'))['state']=='completed':
        from evaluation_tools.summarize_system_parallel_pilot import main as summarize
        summarize()


if __name__=='__main__':main()

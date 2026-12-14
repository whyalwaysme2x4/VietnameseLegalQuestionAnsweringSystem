"""Fresh Union reruns of frozen55 source-loss cases from part3, with provenance."""
from __future__ import annotations
import argparse
import concurrent.futures
import contextlib
import copy
import csv
import ctypes
import gc
import io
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
from evaluation_tools import sonnet55_original_full as suite
from evaluation_tools import laptop_sonnet222 as laptop
from evaluation_tools.checkpoint_runtime import RunLock,atomic_json,atomic_bytes,digest,file_hash
from evaluation_tools.parallel_runtime import NetworkGate,ACTIVE,dispatch,available_memory,backup_checkpoints
from evaluation_tools.system_runtime import SystemStore,SystemExecution
from evaluation_tools.output_limit_defer import DeferredCases,DeferringSystemExecution
from evaluation_tools.api_connection_retry import ConnectionRetry
from evaluation_tools.union_sources import union_top5,merge_mixed,METRICS,chunk_key

BASE=ROOT/'runs/sonnet55_laptop_part3_250_20261214'
RUN=ROOT/'runs/sonnet55_part3_union55_20261214'
BASELINE=RUN/'baseline_130_scored.csv'
from evaluation_tools.retry_deferred_budgets import BudgetExecution
from evaluation_tools.laptop_sonnet250_part3 import configure_store


def read_baseline():
    with BASELINE.open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
    cohort=json.loads((RUN/'cohort_audit.json').read_text(encoding='utf-8'))
    assert file_hash(BASELINE)==cohort['baseline_csv_sha256']
    assert len(rows)==len({int(r['position']) for r in rows})==130
    selected=cohort['selected_positions']
    assert len(selected)==len(set(selected))==55
    assert set(selected)<=set(int(r['position']) for r in rows)
    assert all(473<=n<=722 for n in selected)
    return rows,selected


def check_baseline():
    protected=json.loads((RUN/'protected_baseline.json').read_text(encoding='utf-8'))
    assert all(file_hash(ROOT/name)==value for name,value in protected.items()),'Protected part3 baseline changed'


def case_scope(dataset,n):
    return {'schema':1,'part':0,'first':n,'last':n,'count':1,'full_total':722,
        'dataset_sha256':file_hash(ROOT/suite.DATA['system']),
        'keys':[f'{n-1:06d}:{digest(dataset[n-1])}'],'benchmark':'sonnet55_union55_full_system_rerun'}


@contextlib.contextmanager
def power():
    response=subprocess.run(['powercfg','/getactivescheme'],capture_output=True,text=True)
    match=re.search(r'[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}',response.stdout)
    old=match.group(0) if match else None
    changed=bool(old) and subprocess.run(['powercfg','/setactive','SCHEME_MIN'],capture_output=True).returncode==0
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    atomic_json(RUN/'power_state.json',{'original_scheme':old,'temporary_high_performance':changed})
    try:yield
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        if changed:subprocess.run(['powercfg','/setactive',old],capture_output=True)


def export_rows(path,rows):
    if not rows:return
    stream=io.StringIO(newline='');w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    atomic_bytes(path,stream.getvalue().encode('utf-8'))


def score_results(base,baseline,selected,rows):
    # Free reranker VRAM before native metric embedding; no LLM evaluation.
    import torch
    base.rerank_utils.model_finetune.model.to('cpu');gc.collect();torch.cuda.empty_cache()
    module=suite.module_for('system',RUN);module._make_embedder=lambda:base.embedding
    module.CACHE=RUN/'union_predictions_scored.csv'
    report=module.score(module.pd.DataFrame(rows));atomic_json(RUN/'union_report.json',report)
    data=module.pd.read_csv(module.CACHE)
    assert len(data)==len(rows)
    available=set(int(r['position']) for r in rows)
    paired=[r for r in baseline if int(r['position']) in available]
    comparison={'n_union_completed':len(rows),'n_selected':55,'paired_baseline_means':{k:sum(float(r[k]) for r in paired)/len(paired) for k in METRICS},
        'union_means':report['overall'],'baseline_130_means':{k:sum(float(r[k]) for r in baseline)/130 for k in METRICS},
        'design':'Selected after auditing source loss in completed part3; fresh full pipeline, not frozen-query ablation.',
        'mixed_130_ready':len(rows)==55,'homogeneous':False}
    if len(rows)==55:
        mixed=merge_mixed(baseline,rows,selected)
        module.CACHE=RUN/'mixed_130_predictions.csv'
        mixed_report=module.score(module.pd.DataFrame(mixed))
        mixed_report['design_metadata']={'homogeneous':False,'methods':{'crossencoder_top5_baseline':75,'union_rrf5_cross5':55},
            'selection_rule':'Rerun frozen55 source-loss screen from130 part3 completed rows; keep75 baseline',
            'baseline_csv_sha256':file_hash(BASELINE),'not_a_uniform_union130_benchmark':True}
        atomic_json(RUN/'mixed_130_report.json',mixed_report)
        comparison['mixed_130_means']=mixed_report['overall']
        assert len(module.pd.read_csv(module.CACHE))==130
    atomic_json(RUN/'comparison.json',comparison)
    text=['# Union55 — kết quả có ghi phương pháp','',f"Đã hoàn tất {len(rows)}/55 lượt Union. Các câu còn lại chưa được tính là thành công.",
        '', 'Bảng gộp130 (khi đủ55) là kết quả hỗn hợp75CrossEncoder+55Union, không phải benchmark đồng nhất. Lựa chọn55 dựa trên rà soát mất nguồn sau khi đã có baseline; không dùng làm test độc lập của phương án Union.',
        '', '| Câu | Giây | Cosine | ROUGE-L | Token-F1 gốc | Citation |','|---|---:|---:|---:|---:|---:|']
    for _,r in data.iterrows():text.append(f"| {int(r['position'])} | {float(r['latency_ms'])/1000:.1f} | {r['cosine']:.4f} | {r['rouge_l']:.4f} | {r['token_f1']:.4f} | {int(r['n_references'])} |")
    atomic_bytes(RUN/'RESULTS.md','\n'.join(text).encode('utf-8'))


def run():
    RUN.mkdir(parents=True,exist_ok=True);suite.configure(RUN)
    profile=json.loads((BASE/'execution_profile.json').read_text(encoding='utf-8'))
    import torch
    torch.set_num_threads(profile['cpu_threads']);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    from source.core.config import Settings
    from source.generate.generate import Gemini_Generate
    from pyvi import ViTokenizer
    settings=Settings();assert settings.LLM_PROVIDER=='openai' and settings.OPENAI_MODEL=='claude-sonnet-5-5' and settings.OPENAI_API_KEY
    assert settings.OPENAI_BASE_URL.rstrip('/')=='https://api.shopaikey.com/v1'
    check_baseline()
    baseline,selected=read_baseline()
    with (ROOT/suite.DATA['system']).open(encoding='utf-8',newline='') as f:dataset=list(csv.DictReader(f))
    for row in baseline:
        n=int(row['position']);assert all(dataset[n-1][k]==row[k] for k in ['question','answer','domain'])
        assert row['sample_key']==f'{n-1:06d}:{digest(dataset[n-1])}'
    manifest={'baseline_csv_sha256':file_hash(BASELINE),'dataset_sha256':file_hash(ROOT/suite.DATA['system']),
        'selected_positions':selected,'selected_count':55,'retained_baseline_count':75,
        'selection_rule':'frozen cohort_audit.json source-loss screening', 'cohort_sha256':file_hash(RUN/'cohort_audit.json'),'union_order':'RRF5 then unique CrossEncoder5 from same pool, max10',
        'fresh_full_pipeline':True,'reuse_baseline_answers_in_union':False,'homogeneous_mixed_report':False,
        'execution_profile_sha256':file_hash(BASE/'execution_profile.json')}
    if (RUN/'selection_manifest.json').exists():assert json.loads((RUN/'selection_manifest.json').read_text(encoding='utf-8'))==manifest
    else:atomic_json(RUN/'selection_manifest.json',manifest)
    with contextlib.ExitStack() as stack:
        for path in [RUN/'coordinator.lock',BASE/'coordinator.lock',laptop.RUN/'coordinator.lock',ROOT/'runs/sonnet55_union61_20261214/coordinator.lock',ROOT/'runs/sonnet55_deferred_budget_retry_20261214/coordinator.lock',suite.RUN/'coordinator.lock']:
            stack.enter_context(RunLock(path))
        for name in ['parallel_coordinator','planner','retrieval','system']:
            stack.enter_context(RunLock(ROOT/'runs/gpt6sol_20261211/checkpoints'/(name+'.lock')))
        stack.enter_context(power());stack.enter_context(laptop.tokenizer_guard(ViTokenizer))
        atomic_json(RUN/'source_audit.json',suite.native_audit());suite.ensure_index()
        identity=suite.lineage(ROOT,ROOT/'runs/gpt6sol_20261211',settings)
        db=sqlite3.connect((BASE/'checkpoints/system_part3.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)
        try:old=json.loads(db.execute("select value from meta where key='identity'").fetchone()[0])['pipeline']
        finally:db.close()
        for k in laptop.LINEAGE_FIELDS:assert identity.get(k)==old.get(k),f'Baseline lineage changed: {k}'
        identity['union55_policy']={'manifest_sha256':file_hash(RUN/'selection_manifest.json'),'runner_sha256':file_hash(Path(__file__)),
            'helpers_sha256':{n:file_hash(ROOT/'evaluation_tools'/n) for n in ['union_sources.py','laptop_sonnet222.py','retry_deferred_budgets.py','laptop_sonnet250_part3.py','output_limit_defer.py',
                'system_runtime.py','retrieval_runtime.py','parallel_runtime.py','checkpoint_runtime.py','api_connection_retry.py','sonnet55_original_full.py']},
            'sources':'union_rrf5_cross5','max_sources':10,'no_prompt_or_budget_change_vs_part3':True,'grader_max_tokens':2048,'checker_max_tokens':4096,'defer_empty':True,'defer_truncated_output':True}
        (RUN/'checkpoints').mkdir(exist_ok=True)
        gate=NetworkGate(RUN/'checkpoints/api_dispatch.sqlite3',target=32,ceiling=35,initial=4,maximum=6);stack.callback(gate.close)
        union_scope={'keys':[f'{n-1:06d}:{digest(dataset[n-1])}' for n in selected],'dataset_sha256':file_hash(ROOT/suite.DATA['system'])}
        deferred=DeferredCases(RUN,union_scope);engines={}
        for n in selected:
            folder=RUN/'cases'/f'question_{n}';folder.mkdir(parents=True,exist_ok=True)
            m=suite.module_for('system',folder);scope=case_scope(dataset,n)
            store=SystemStore(folder/'checkpoints/system.sqlite3',{'pipeline':identity,'stage':'system','dataset':file_hash(m.DATASET)},scope)
            stack.callback(store.close);configure_store(store,scope)
            e=BudgetExecution(folder,'system',m,identity,store=store,scope=scope,gate=gate,export_lock=threading.RLock(),deferred=deferred,stop_on_quota=True)
            engines[n]=e
        def records():
            result=[]
            for n,e in engines.items():
                for key,row in e.store.records().items():result.append({'position':n,'sample_key':key,'selection_method':'union_rrf5_cross5',**row})
            return result
        started=time.perf_counter();active={};last_export=-1
        def status(state,**extra):
            nonlocal last_export
            rows=records()
            if len(rows)!=last_export:export_rows(RUN/'union_predictions.raw.csv',rows);last_export=len(rows)
            atomic_json(RUN/'status.json',{'state':state,'pid':os.getpid(),'completed':len(rows),'total':55,
                'active_positions':sorted(active.values()),'deferred_positions':deferred.positions(),'deferred_count':len(deferred.keys()),
                'eligible_remaining':55-len(rows)-len(deferred.keys()),'api_gate':gate.snapshot(),'memory':available_memory(),
                'model':settings.OPENAI_MODEL,'source_selection':'union_rrf5_cross5','max_sources':10,'baseline_retained':75,
                'mixed_130_ready':len(rows)==55,'mixed_report_homogeneous':False,'updated_utc':suite.now(),'attempt_wall_seconds':time.perf_counter()-started,**extra})
        try:
            status('loading_shared_pipeline')
            base=suite.module_for('system',RUN)._build_orchestrator()
            connection=laptop.reuse_qdrant_connection(base.qdrant_utils.qdrant,True);stack.callback(connection.client.close)
            def local_event(info):
                e=ACTIVE.get()
                if e and e.current:atomic_json(RUN/'local_observations'/e.current[:6]/f'{time.time_ns()}.json',info)
            adapter=laptop.CrossExecution(base.rerank_utils.model_finetune,profile,torch,local_event)
            base.rerank_utils.model_finetune.predict=adapter.predict
            original=base.rerank_utils.rerank_documents_finetune
            def select_union(query,documents):
                cross=original(query,documents);e=ACTIVE.get();assert e and e.current
                try:result=union_top5(documents,cross)
                except BaseException:e.had_error=True;gate.stop('union_selection_error');raise
                atomic_json(RUN/'selection_receipts'/e.current[:6]/f'ordinal_{e.ordinal}.json',{'query':query,'pool_sha256':digest(documents),
                    'rrf_pool':documents,'cross_top5':cross,'selected_count':len(result),'selected':result})
                return result
            base.rerank_utils.rerank_documents_finetune=select_union
            pipeline=laptop.LaptopPipeline(base)
            for e in engines.values():e.module._build_orchestrator=pipeline.clone
            pending=[n for n,e in engines.items() if not e.store.records() and e.keys[n-1] not in deferred.keys()]
            def worker(n):
                e=engines[n];t=time.perf_counter()
                try:e.predict(Gemini_Generate,indices=[n-1])
                finally:
                    e.export();atomic_json(RUN/'timings'/f'question_{n}_{time.time_ns()}.json',{'position':n,'seconds':time.perf_counter()-t,'fresh_calls':e.fresh,'replayed_calls':e.replayed})
                    print(f'[union55] question={n} completed={len(records())}/55 deferred={len(deferred.keys())}',flush=True)
            with suite.api_observer(RUN/'observations',settings),dispatch(Gemini_Generate,gate,retry_policy=ConnectionRetry(RUN)),concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                while pending or active:
                    if (RUN/'stop.json').exists():gate.stop('operator_stop')
                    for f in list(active):
                        if not f.done():continue
                        n=active.pop(f);key=engines[n].keys[n-1]
                        try:f.result()
                        except BaseException as exc:
                            atomic_json(RUN/'worker_errors'/f'{n}_{time.time_ns()}.json',{'position':n,'exception_class':type(exc).__name__})
                            if key not in deferred.keys():gate.stop('worker_error')
                        if not engines[n].store.records() and key not in deferred.keys():gate.stop('sample_incomplete')
                    memory=available_memory();pressure=memory['commit_gib']<1 or memory['physical_gib']<.35
                    limit=min(6,gate.snapshot()['in_flight_limit'])
                    while pending and len(active)<limit and not gate.halted.is_set() and not pressure:
                        n=pending.pop(0);active[pool.submit(worker,n)]=n
                    status('draining' if gate.halted.is_set() else ('memory_wait' if pressure else 'running'),queued=len(pending))
                    if not active and (not pending or gate.halted.is_set()):break
                    if not active and pressure:raise RuntimeError('Insufficient memory headroom')
                    time.sleep(1)
            if gate.halted.is_set():status('paused_or_incomplete');return 75
            rows=records()
            if rows:status('scoring');score_results(base,baseline,selected,rows)
            status('completed' if len(rows)==55 else 'waiting_deferred')
            return 0 if len(rows)==55 else 76
        except BaseException as exc:gate.stop(type(exc).__name__);status('interrupted',exception_class=type(exc).__name__);raise
        finally:
            for e in engines.values():e.export();backup_checkpoints(e.run,'union_exit')
            backup_checkpoints(RUN,'union_exit');check_baseline()


def supervise():
    RUN.mkdir(parents=True,exist_ok=True)
    with RunLock(RUN/'supervisor.lock'),(RUN/'runner.stdout.log').open('a',encoding='utf-8') as out,(RUN/'runner.stderr.log').open('a',encoding='utf-8') as err:
        p=subprocess.Popen([sys.executable,'-X','utf8','-X','faulthandler','-u',str(Path(__file__)),'run'],cwd=ROOT,
            env={**os.environ,'OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8'},stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
        atomic_json(RUN/'launcher.json',{'pid':p.pid,'supervisor_pid':os.getpid(),'updated_utc':suite.now()})
        code=p.wait();atomic_json(RUN/'process_exit.json',{'code':code,'updated_utc':suite.now()})


def resume(retry_deferred=False):
    with RunLock(RUN/'supervisor.lock'),RunLock(RUN/'coordinator.lock'):
        if retry_deferred:
            _,selected=read_baseline()
            with (ROOT/suite.DATA['system']).open(encoding='utf-8',newline='') as f:data=list(csv.DictReader(f))
            scope={'keys':[f'{n-1:06d}:{digest(data[n-1])}' for n in selected],'dataset_sha256':file_hash(ROOT/suite.DATA['system'])}
            DeferredCases(RUN,scope).release()
        archive=RUN/'attempts'/('resume_'+str(time.time_ns()));archive.mkdir(parents=True)
        paths=[RUN/name for name in ['stop.json','quota_pause.json','status.json','launcher.json','process_exit.json','failure.json']]
        paths+=list((RUN/'cases').glob('question_*/quota_pause.json'))
        for path in paths:
            if path.exists():
                target=archive/path.relative_to(RUN);target.parent.mkdir(parents=True,exist_ok=True);path.replace(target)
    supervise()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','supervise','status','stop','resume','retry-deferred']);a=p.parse_args()
    if a.mode=='supervise':supervise()
    elif a.mode in ('resume','retry-deferred'):resume(a.mode=='retry-deferred')
    elif a.mode=='status':print((RUN/'status.json').read_text(encoding='utf-8'))
    elif a.mode=='stop':atomic_json(RUN/'stop.json',{'reason':'operator_stop'})
    else:
        try:code=run()
        except BaseException as exc:atomic_json(RUN/'failure.json',{'exception_class':type(exc).__name__});print('Stopped:',type(exc).__name__,flush=True);code=75
        sys.exit(code)

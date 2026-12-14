"""Fresh model-only System comparison on ten previously refused questions."""
from __future__ import annotations
import contextlib
import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import sys
import threading

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation_tools.original20_rerank_ab import audit,configure,module_for,scope_for
from evaluation_tools.checkpoint_runtime import RunLock,atomic_json,atomic_bytes,digest,file_hash,lineage
from evaluation_tools.parallel_runtime import NetworkGate,dispatch,backup_checkpoints,ACTIVE
from evaluation_tools.system_runtime import SystemExecution,SystemStore,SharedSystemPipeline
from evaluation_tools.api_connection_retry import ConnectionRetry,DELAYS
from evaluation_tools.gpt62sol_generator_structured10 import RESPONSE_FORMAT

RUN=ROOT/'runs/claude_sonnet55_refusal10_20261213'
POSITIONS=[10,11,13,26,35,37,41,42,43,44]
MODEL='claude-sonnet-5-5'


def schema_wrapper():
    """Reuse the exact existing wrapper logic with the requested model guard."""
    import inspect
    from evaluation_tools import gpt62sol_generator_structured10 as original
    source=inspect.getsource(original.generator_structured_output)
    needle="body.get('model') == 'gpt-6.2-sol'"
    assert source.count(needle)==1
    source=source.replace(needle,"body.get('model') == settings.OPENAI_MODEL")
    namespace=dict(original.__dict__)
    exec(compile(source,'generator_schema_same_logic_model_guard_only','exec'),namespace)
    return namespace['generator_structured_output']


def selected_scope(rows,position):
    return {'schema':1,'part':1,'first':position,'last':position,'count':1,'full_total':722,
        'dataset_sha256':file_hash(ROOT/'source_research/Eval_System/eval_system_dataset.csv'),
        'keys':[f'{position-1:06d}:{digest(rows[position-1])}'],
        'benchmark':'original_system_claude55_refusal10_single_case'}


def provider_error(exc):
    """Only controlled error identifiers; never response text/headers/secrets."""
    response=getattr(exc,'response',None)
    value={'exception_class':type(exc).__name__,'http_status':getattr(response,'status_code',None)}
    if hasattr(exc,'reason'):value['reason']=exc.reason
    if response is not None:
        try:
            error=response.json().get('error')
            if isinstance(error,dict):
                import re
                for k in ['code','type']:
                    v=error.get(k)
                    if isinstance(v,str) and re.fullmatch(r'[A-Za-z0-9_.-]{1,100}',v):value[k]=v
        except (ValueError,AttributeError):pass
    return value


@contextlib.contextmanager
def capture_api_errors():
    """Classify provider errors without persisting uncontrolled error strings."""
    import httpx
    import uuid
    original=httpx.post
    def post(*args,**kwargs):
        response=original(*args,**kwargs)
        if response.status_code>=400:
            category='provider_http_error'
            try:
                body=response.json()
                text=json.dumps(body.get('error',body.get('message',{})),ensure_ascii=False).lower()
                if any(s in text for s in ['model_not_found','modelnotfound','unknown model','model not found','does not exist','no available channel','unsupported model','model is not supported','模型不存在','无可用渠道','模型不支持']):
                    category='model_unavailable_or_no_channel'
                elif 'temperature' in text or 'top_p' in text:category='sampling_parameters_rejected'
                elif 'response_format' in text or 'json_schema' in text:category='structured_output_rejected'
            except (ValueError,AttributeError):pass
            execution=ACTIVE.get()
            atomic_json(RUN/'api_error_receipts'/f'{uuid.uuid4().hex}.json',{
                'http_status':response.status_code,'category':category,'requested_model':MODEL,
                'sample_key':execution.current if execution else None,
                'ordinal':execution.ordinal-1 if execution else None})
        return response
    httpx.post=post
    try:yield
    finally:httpx.post=original


def merge_results(case_folders,baseline):
    scored=[]
    for position,folder in zip(POSITIONS,case_folders):
        with (folder/'predictions.csv').open(encoding='utf-8',newline='') as f:records=list(csv.DictReader(f))
        assert len(records)==1
        row=records[0];old=baseline[position-1]
        assert all(row[k]==old[k] for k in ['domain','question','answer'])
        scored.append({'position':position,**row})
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(scored[0]));writer.writeheader();writer.writerows(scored)
    atomic_bytes(RUN/'predictions.csv',stream.getvalue().encode('utf-8'))
    def average(rows):return {k:sum(float(r[k]) for r in rows)/len(rows) for k in ['cosine','rouge_l','token_f1']}
    old=[baseline[n-1] for n in POSITIONS]
    report={'n':10,'positions':POSITIONS,'model':MODEL,'reranker':False,'generator_schema':True,
        'current':average(scored),'baseline_gpt62sol':average(old),'metrics':'unmodified native incl original Token-F1'}
    atomic_json(RUN/'report.json',report)
    pairs=[{'position':n,'question':new['question'],'reference_answer':new['answer'],'old':previous,'new':new} for n,previous,new in zip(POSITIONS,old,scored)]
    atomic_json(RUN/'comparison.json',{'pairs':pairs,'report':report,'limits':'Ten known failure cases, not an independent benchmark. Model/provider alias changed across all LLM roles; no historical author-Claude trace.'})
    lines=['# Claude Sonnet5.5 alias — 10 câu từ chối cũ','',
        '| Câu | Cosine GPT6.2 | Cosine Claude | ROUGE-L Claude | Token-F1 gốc Claude | Giây Claude | Nguồn |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for p in pairs:
        a,b=p['old'],p['new']
        lines.append(f"| {p['position']} | {float(a['cosine']):.4f} | {float(b['cosine']):.4f} | {float(b['rouge_l']):.4f} | {float(b['token_f1']):.4f} | {float(b['latency_ms'])/1000:.3f} | {b['n_references']} |")
        
    for p in pairs:lines+=['',f"## Câu {p['position']}",'',p['question'],'',p['new']['system_answer']]
    atomic_bytes(RUN/'COMPARISON.md','\n'.join(lines).encode('utf-8'))


def main():
    RUN.mkdir(parents=True,exist_ok=True);configure(RUN)
    from source.core.config import Settings
    from source.generate.generate import Gemini_Generate
    settings=Settings()
    assert settings.LLM_PROVIDER=='openai' and settings.OPENAI_MODEL==MODEL and settings.OPENAI_API_KEY
    assert settings.OPENAI_BASE_URL.rstrip('/')=='https://api.shopaikey.com/v1'
    rows,_=scope_for();assert len(rows)==722 and len(POSITIONS)==len(set(POSITIONS))==10
    with (ROOT/'runs/gpt62sol_structured_remaining212_20261213/combined_first222/predictions.csv').open(encoding='utf-8',newline='') as f:baseline=list(csv.DictReader(f))
    assert all(baseline[n-1]['system_answer'].startswith('Xin lỗi bạn') for n in POSITIONS)
    atomic_json(RUN/'source_audit.json',audit())
    sys.path.insert(0,str(ROOT/'runs/gpt6sol_20261211'))
    from run_parallel_evals import ensure_qdrant
    from observe_api_metadata import observe_api_metadata
    with contextlib.ExitStack() as stack:
        for name in ['parallel_coordinator','planner','retrieval','system']:
            stack.enter_context(RunLock(ROOT/'runs/gpt6sol_20261211/checkpoints'/(name+'.lock')))
        stack.enter_context(RunLock(RUN/'coordinator.lock'))
        ensure_qdrant()
        identity=lineage(ROOT,ROOT/'runs/gpt6sol_20261211',settings)
        previous=json.loads((ROOT/'runs/gpt62sol_generator_structured_first10_20261213/completed_bundle.json').read_text(encoding='utf-8'))['pipeline_identity']
        for field in ['files','model_files','options','python','packages','git_index_manifest_sha256']:
            assert identity.get(field)==previous.get(field),field
        assert {k:v for k,v in identity['settings'].items() if k!='OPENAI_MODEL'}=={k:v for k,v in previous['settings'].items() if k!='OPENAI_MODEL'}
        identity['selected_model_comparison']={'positions':POSITIONS,'model':MODEL,'reranker':False,'workers':1,
            'generator_only_schema':RESPONSE_FORMAT,'runner_sha256':file_hash(Path(__file__)),
            'retry_delays_seconds':list(DELAYS),'sampling_and_prompts':'unchanged from GPT6.2 run'}
        (RUN/'checkpoints').mkdir(exist_ok=True)
        gate=NetworkGate(RUN/'checkpoints/api_dispatch.sqlite3',target=32,ceiling=35,initial=1,maximum=1)
        stack.callback(gate.close)
        engines=[];folders=[]
        for n in POSITIONS:
            folder=RUN/'cases'/f'question_{n}';folder.mkdir(parents=True,exist_ok=True);folders.append(folder)
            module=module_for('without_rerank',folder);scope=selected_scope(rows,n)
            store=SystemStore(folder/'checkpoints/system_part1.sqlite3',{'pipeline':identity,'stage':'system','dataset':file_hash(module.DATASET)},scope)
            stack.callback(store.close)
            engines.append(SystemExecution(folder,'system',module,identity,store=store,scope=scope,gate=gate,export_lock=threading.RLock(),stop_on_quota=True))
        def status(state,**extra):
            atomic_json(RUN/'status.json',{'state':state,'pid':os.getpid(),'model':MODEL,'positions':POSITIONS,
                'total':10,'completed':sum(bool(e.store.records()) for e in engines),'reranker':False,'generator_schema':True,
                'updated_utc':datetime.now(timezone.utc).isoformat(),'api_gate':gate.snapshot(),**extra})
        try:
            status('loading_pipeline')
            base=engines[0].module._build_orchestrator();pipeline=SharedSystemPipeline(base)
            for engine in engines:
                engine.module._build_orchestrator=pipeline.clone
                engine.module._make_embedder=lambda:base.embedding
            wrapper=schema_wrapper()
            with capture_api_errors(),dispatch(Gemini_Generate,gate,retry_policy=ConnectionRetry(RUN)):
                for n,engine,folder in zip(POSITIONS,engines,folders):
                    if not engine.store.records():
                        status('running',current_question=n)
                        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                        with observe_api_metadata(folder/'observations'/stamp),wrapper(folder,settings):
                            engine.predict(Gemini_Generate,indices=[n-1])
                    if not engine.store.records() or gate.halted.is_set():
                        status('paused_or_incomplete',current_question=n)
                        return
                    engine.score_part();engine.bundle();backup_checkpoints(folder,'case_completed')
                    status('running',last_completed=n)
            merge_results(folders,baseline)
            status('completed')
        except BaseException as exc:
            status('interrupted',**provider_error(exc))
            raise
        finally:
            for engine,folder in zip(engines,folders):
                engine.export();backup_checkpoints(folder,'exit')
            backup_checkpoints(RUN,'exit')


if __name__=='__main__':main()

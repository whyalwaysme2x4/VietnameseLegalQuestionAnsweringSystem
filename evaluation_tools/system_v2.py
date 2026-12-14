"""Separate System-v2 runner/exporter. Native pipeline and native metrics unchanged.

validate is offline and safe by default; only the explicit run command calls LLM APIs.
"""
from __future__ import annotations
import argparse
import collections
import concurrent.futures
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import threading
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from build_system_v2_corpus import norm
from finalize_system_v2 import DEST, RESULT_FIELDS, csv_bytes
from evaluation_tools.checkpoint_runtime import atomic_bytes, atomic_json, digest, file_hash, RunLock

NATIVE = ROOT/'source_research/Eval_System/eval_system.py'
INPUT = DEST/'eval_system_v2_native.csv'

def rows_and_scope():
    with INPUT.open(encoding='utf-8',newline='') as stream:
        native = list(csv.DictReader(stream))
    rich = [json.loads(line) for line in (DEST/'eval_system_v2.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(native)!=400 or len(rich)!=400:
        raise ValueError('System v2 requires 400 frozen rows')
    for a,b in zip(native,rich):
        if any(a[k]!=b[k] for k in ['domain','question','answer']):
            raise ValueError('Native input differs from reference dataset')
    keys = [f'{i:06d}:{digest(r)}' for i,r in enumerate(native)]
    return rich, {'schema':1,'part':1,'first':1,'last':400,'count':400,'full_total':400,
        'dataset_sha256':file_hash(INPUT),'keys':keys,'benchmark':'eval_system_v2'}

def validate():
    freeze = json.loads((DEST/'freeze_manifest.json').read_text(encoding='utf-8'))
    for name,expected in freeze['files'].items():
        path = (DEST/name).resolve()
        if DEST.resolve() not in path.parents or file_hash(path)!=expected:
            raise ValueError('Frozen benchmark file changed: '+name)
    if file_hash(NATIVE)!=freeze['native_eval_sha256']:
        raise ValueError('Native evaluator has changed')
    rich,scope = rows_and_scope()
    word_paths = {s['word_file']:s['word_sha256'] for r in rich for s in r['gold_sources']}
    ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    paras={}
    for name,expected in word_paths.items():
        path=(ROOT/name).resolve()
        if ROOT not in path.parents or file_hash(path)!=expected:
            raise ValueError('Word source changed: '+name)
        with zipfile.ZipFile(path) as z:
            body=ET.fromstring(z.read('word/document.xml'))
        paras[name]=[''.join(t.text or '' for t in p.findall('.//w:t',ns)) for p in body.findall('.//w:p',ns)]
    for r in rich:
        for s in r['gold_sources']:
            text='\n'.join(paras[s['word_file']][i] for i in s['word_paragraph_indices'])
            if norm(text)!=norm(s['evidence_text']) or hashlib.sha256(s['evidence_text'].encode()).hexdigest()!=s['evidence_sha256']:
                raise ValueError('Evidence differs from Word: '+r['sample_id'])
    return {'benchmark':'eval_system_v2','questions':len(rich),'word_files_verified':len(word_paths),
        'gold_passages_verified':sum(len(r['gold_sources']) for r in rich),'quota':freeze['quotas'],'api_calls':0}

def module_for(run):
    spec=importlib.util.spec_from_file_location('system_v2_native',NATIVE)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    module.DATASET=INPUT
    module.CACHE=run/'predictions.csv'; module.REPORT=run/'report.json'
    return module

def verify_live_gold():
    """Read-only local Qdrant verification; never embeds, updates or reindexes."""
    rich,_=rows_and_scope()
    expected={}
    for r in rich:
        for source in r['gold_sources']:
            for point in source['qdrant_point_ids']:
                expected[point]=source
    ids=sorted(expected)
    for start in range(0,len(ids),100):
        request=urllib.request.Request('http://127.0.0.1:6333/collections/Domain_Law/points',
            data=json.dumps({'ids':ids[start:start+100],'with_payload':True,'with_vector':False}).encode(),
            headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request,timeout=30) as response:
            points=json.load(response)['result']
        if {str(p['id']) for p in points}!=set(ids[start:start+100]):
            raise ValueError('Frozen gold point missing from live index')
        for point in points:
            source=expected[str(point['id'])]; meta=point['payload']['metadata']
            if (hashlib.sha256(meta['OriginalContent'].encode()).hexdigest()!=source['original_chunk_sha256']
                or meta['SoHieu']!=source['document_number'] or meta['Article']!=source['article']
                or point['payload']['page_content']!=meta['SemanticChunk-Content']):
                raise ValueError('Live gold point differs from frozen corpus')
    return {'gold_points_verified':len(ids)}

def export_results(run):
    rich,scope=rows_and_scope()
    db=run/'checkpoints/system_part1.sqlite3'
    records,events,partial,errors={},{},set(),{}
    identity={}
    if db.exists():
        with contextlib.closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)) as conn:
            if conn.execute('PRAGMA integrity_check').fetchone()[0]!='ok':
                raise ValueError('Checkpoint integrity check failed')
            meta={k:json.loads(v) for k,v in conn.execute('SELECT key,value FROM meta')}
            if meta['partition']!=scope:
                raise ValueError('Checkpoint is not the frozen System v2 dataset')
            identity=meta.get('identity',{}).get('pipeline',{}).get('settings',{})
            records={k:json.loads(v) for k,v in conn.execute('SELECT key,value FROM samples WHERE completed=1')}
            partial={k for k, in conn.execute('SELECT DISTINCT sample FROM calls')}
            for k,kind in conn.execute('SELECT sample,kind FROM errors ORDER BY id'):
                errors[k]=kind
            for k,p in conn.execute('SELECT sample,payload FROM events ORDER BY id'):
                event=json.loads(p)
                if event.get('type')=='final': events[k]=event
    scored={}
    scored_file=run/'predictions.scored.csv'
    if scored_file.exists():
        with scored_file.open(encoding='utf-8-sig',newline='') as stream:
            scored={r['sample_id']:r for r in csv.DictReader(stream)}
    results=[]
    for r,k in zip(rich,scope['keys']):
        value=records.get(k,{})
        answer=value.get('system_answer','')
        row={field:r[field] for field in ['sample_id','domain','question_type','question','reference_answer']}
        row.update({'sample_answer':r['reference_answer'],'system_response':answer,'system_answer':answer,
            'status':'completed' if k in records else ('error' if k in errors else ('partial' if k in partial else 'not_run')),
            'error_type':errors.get(k,'') if k not in records else '',
            'citations_json':json.dumps(events.get(k,{}).get('references',[]),ensure_ascii=False),
            'run_id':run.name,'provider':identity.get('LLM_PROVIDER',''),'model':identity.get('OPENAI_MODEL','')})
        row.update({f:value.get(f,'') for f in ['plan_intent','plan_tool','n_references','latency_ms']})
        previous=scored.get(r['sample_id'],{})
        if previous.get('system_response')!=answer or previous.get('question')!=r['question']:
            previous={}
        row.update({f:previous.get(f,'') for f in ['cosine','rouge_l','token_f1']})
        results.append(row)
    atomic_bytes(run/'system_results.csv',csv_bytes(results,RESULT_FIELDS))
    return results

def configure_cache():
    base=Path.home()/'.cache/legalqa-original-gpt-eval'
    os.environ['HF_HUB_CACHE']=str(base/'hf_hub')
    os.environ['HF_MODULES_CACHE']=str(base/'hf_modules')
    os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'

def verify_scoring_lineage(run):
    """Reject scoring with changed source/model/cache, even without another LLM call."""
    from source.core.config import Settings
    from evaluation_tools.checkpoint_runtime import lineage
    with contextlib.closing(sqlite3.connect((run/'checkpoints/system_part1.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)) as db:
        expected=json.loads(db.execute("SELECT value FROM meta WHERE key='identity'").fetchone()[0])['pipeline']
    current=lineage(ROOT,run,Settings())
    extra=expected.pop('system_v2')
    if extra['freeze_sha256']!=file_hash(DEST/'freeze_manifest.json') or extra['runner_sha256']!=file_hash(Path(__file__)):
        raise ValueError('Scoring runner or frozen references differ from the inference run')
    # The current LLM provider is not used for numeric scoring. The saved run
    # identity continues to label which model produced the responses.
    for identity in (expected,current):
        for field in ['LLM_PROVIDER','OPENAI_BASE_URL','OPENAI_MODEL']:
            identity.get('settings',{}).pop(field,None)
    if expected!=current:
        raise ValueError('Scoring source/model/package/config lineage differs from inference')

def score(run,allow_partial=False,embedder=None):
    validate()
    results=export_results(run)
    complete=sum(r['status']=='completed' for r in results)
    if not complete or (complete!=400 and not allow_partial):
        raise ValueError(f'Completed {complete}/400; final score requires all 400. --allow-partial labels a partial report.')
    configure_cache()
    if embedder is None:verify_scoring_lineage(run)
    module=module_for(run)
    if embedder is not None: module._make_embedder=lambda:embedder
    module.CACHE=run/'scoring.native.tmp.csv'
    # Call the original score function verbatim, including its original Token-F1.
    df=module.pd.DataFrame([{k:r[k] for k in ['domain','question']} | {'answer':r['reference_answer'],
        'system_answer':r['system_response'],'plan_intent':r['plan_intent'],'plan_tool':r['plan_tool']} for r in results])
    report=module.score(df)
    measured=module.pd.read_csv(module.CACHE,keep_default_na=False)
    metrics={r['question']:{f:r[f] for f in ['cosine','rouge_l','token_f1']} for _,r in measured.iterrows()}
    for r in results:r.update(metrics[r['question']])
    atomic_bytes(run/'predictions.scored.csv',csv_bytes(results,RESULT_FIELDS))
    def by_type(kind):
        questions=[r['question'] for r in results if r['question_type']==kind and r['status']=='completed']
        subset=measured[measured.question.isin(questions)]
        return {'n':len(subset),**{metric:float(subset[metric].astype(float).mean()) if len(subset) else 0.0
            for metric in ['cosine','rouge_l','token_f1']}}
    report.update({'benchmark':'eval_system_v2','completed':complete,'full_dataset':complete==400,
        'token_f1_implementation':'original set intersection; unchanged','dataset_sha256':file_hash(INPUT),
        'by_question_type':{kind:by_type(kind) for kind in ['direct','situational','multi_source']}})
    atomic_json(run/'report.json',report)
    export_results(run)
    return report

def pending_indices(keys, completed, limit=0):
    if not 0 <= limit <= len(keys):
        raise ValueError('Limit must be between zero and the frozen dataset size')
    return [i for i in range(limit or len(keys)) if keys[i] not in completed]

def run_system(run,limit=0,workers=2,skip_memory_check=False):
    validate()
    if workers not in (1,2): raise ValueError('Use one or two shared-pipeline workers')
    configure_cache()
    os.environ['DB_PATH']=str(run/'system_eval_chat_history.db')
    from source.core.config import Settings
    from source.generate.generate import Gemini_Generate
    from evaluation_tools.checkpoint_runtime import lineage,ApiPause
    from evaluation_tools.parallel_runtime import NetworkGate,dispatch,backup_checkpoints,available_memory
    from evaluation_tools.system_runtime import SystemStore,SystemExecution,SharedSystemPipeline
    sys.path.insert(0,str(ROOT/'runs/gpt6sol_20261211'))
    from run_parallel_evals import ensure_qdrant
    # The legacy helper imports an environment module; restore this run's isolated DB.
    os.environ['DB_PATH']=str(run/'system_eval_chat_history.db')
    settings=Settings()
    if settings.LLM_PROVIDER!='openai': raise ValueError('This runner expects the configured OpenAI-compatible adapter')
    if (run/'quota_pause.json').exists() or (run/'parallel_stop.json').exists():
        raise ValueError('Pause marker present; inspect it before resuming')
    with contextlib.ExitStack() as locks:
        # Coordinate with the old runner; never run two uncoordinated API budgets here.
        control=ROOT/'runs/gpt6sol_20261211/checkpoints'
        for name in ['parallel_coordinator','planner','retrieval','system']:
            locks.enter_context(RunLock(control/(name+'.lock')))
        locks.enter_context(RunLock(run/'checkpoints/v2.lock'))
        ensure_qdrant()
        live_receipt=verify_live_gold()
        identity=lineage(ROOT,run,settings)
        identity['system_v2']={'freeze_sha256':file_hash(DEST/'freeze_manifest.json'),
            'runner_sha256':file_hash(Path(__file__)),'dataset_sha256':file_hash(INPUT),
            'live_gold_verification':live_receipt,'selected_first':1,'selected_last':limit or 400,
            'memory_guard_skipped_by_operator':skip_memory_check}
        rich,scope=rows_and_scope()
        store=SystemStore(run/'checkpoints/system_part1.sqlite3',{'pipeline':identity,'stage':'system','dataset':file_hash(INPUT)},scope)
        gate=NetworkGate(run/'checkpoints/api_dispatch.sqlite3',target=32,ceiling=35,initial=workers,maximum=workers)
        pipeline=None
        export_lock=threading.RLock()
        def engine(module):
            return SystemExecution(run,'system',module,identity,store=store,stop_on_quota=True,
                scope=scope,gate=gate,export_lock=export_lock)
        def status(state):
            completed=store.records()
            selected_keys=scope['keys'][:limit or 400]
            atomic_json(run/'status.json',{'benchmark':'eval_system_v2','state':state,'completed':len(store.records()),
                'total':400,'selected_total':len(selected_keys),'selected_completed':sum(k in completed for k in selected_keys),
                'memory_guard_skipped_by_operator':skip_memory_check,
                'pid':os.getpid(),'api_gate':gate.snapshot(),'web':False,'session_id':None})
        try:
            baseline=module_for(run); active=engine(baseline)
            indices=pending_indices(scope['keys'],store.records(),limit)
            if indices:
                memory=available_memory()
                if not skip_memory_check and (memory['physical_gib']<2 or memory['commit_gib']<12):
                    status('insufficient_memory'); raise RuntimeError('Need 2 GiB free physical and 12 GiB commit headroom; no model loaded')
                status('loading_pipeline')
                pipeline=SharedSystemPipeline(baseline._build_orchestrator())
                backup_checkpoints(run,'before_v2')
                def worker(shard):
                    module=module_for(run); module._build_orchestrator=pipeline.clone
                    engine(module).predict(Gemini_Generate,indices=shard)
                with dispatch(Gemini_Generate,gate),concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    futures=[pool.submit(worker,indices[n::workers]) for n in range(workers) if indices[n::workers]]
                    try:
                        while not all(f.done() for f in futures):
                            if (run/'parallel_stop.json').exists() or (run/'quota_pause.json').exists():gate.stop('pause_marker')
                            if any(f.done() and f.exception() is not None for f in futures):gate.stop('worker_error')
                            status('draining' if gate.halted.is_set() else 'running')
                            time.sleep(2)
                    except KeyboardInterrupt:gate.stop('operator_requested_stop')
                    for future in futures:
                        try:future.result()
                        except BaseException as exc:
                            gate.stop(type(exc).__name__)
            active.export(); export_results(run)
            complete=len(store.records())==400
            selected_complete=not pending_indices(scope['keys'],store.records(),limit)
            status('completed' if complete else ('selected_subset_completed' if selected_complete else 'paused_or_partial'))
            if selected_complete:
                report=score(run,allow_partial=not complete,embedder=pipeline.base.embedding if pipeline else None)
                report['selection']={'first':1,'last':limit or 400,'selected_total':limit or 400,
                    'selected_completed':sum(k in store.records() for k in scope['keys'][:limit or 400])}
                atomic_json(run/'report.json',report)
            return selected_complete
        finally:
            try:
                export_results(run)
                backup_checkpoints(run,'v2_exit')
            finally:
                gate.close(); store.close()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['validate','run','export','score'])
    parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--allow-partial',action='store_true')
    parser.add_argument('--skip-memory-check',action='store_true',help='Only when the operator explicitly authorizes bypassing the memory guard')
    args=parser.parse_args()
    if args.mode=='validate':result=validate()
    else:
        if args.run_dir is None:parser.error('--run-dir is required')
        run=args.run_dir.resolve()
        base=(ROOT/'runs/system_v2').resolve()
        if base not in run.parents:parser.error('Use a NEW subdirectory under runs/system_v2, separate from old benchmarks')
        run.mkdir(parents=True,exist_ok=True)
        if args.mode=='run':result={'selected_scope_completed':run_system(run,args.limit,args.workers,args.skip_memory_check)}
        elif args.mode=='export':validate();result={'rows':len(export_results(run))}
        else:result=score(run,args.allow_partial)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()

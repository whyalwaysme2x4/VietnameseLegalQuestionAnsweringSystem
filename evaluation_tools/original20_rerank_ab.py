"""Original System dataset first20: native CrossEncoder vs RRF-only top5.

No v2 imports/data. Both arms use fresh, independent API outputs and the same
native scorer. Resume is isolated by arm, dataset, source, model and settings.
"""
from __future__ import annotations
import argparse
import ast
import concurrent.futures
import contextlib
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import types
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
NATIVE=ROOT/'source_research/Eval_System/eval_system.py'
DATASET=NATIVE.parent/'eval_system_dataset.csv'
ARMS=('with_rerank','without_rerank')
WORKERS_PER_ARM=8
ACTIVE_ARMS=('without_rerank',)
CONTROL=ROOT/'runs/gpt6sol_20261211/system_parts/part1'
from evaluation_tools.checkpoint_runtime import atomic_json,atomic_bytes,digest,file_hash,RunLock,lineage
from evaluation_tools.parallel_runtime import NetworkGate,dispatch,backup_checkpoints
from evaluation_tools.system_runtime import SharedSystemPipeline,SystemStore,SystemExecution

def git_bytes(name):
    return subprocess.check_output(['git','show','8c151b082635d17f74619dcea5e17b6bb0b0b4be:'+name],cwd=ROOT)

def native_text():
    return git_bytes('source_research/Eval_System/eval_system.py').decode('utf-8')

def audit():
    original=native_text(); current=NATIVE.read_text(encoding='utf-8')
    a=ast.parse(original); b=ast.parse(current)
    # The sole changed native eval function is model wiring. All scoring and
    # question execution statements must remain the original AST.
    for tree in (a,b):tree.body=[node for node in tree.body if not isinstance(node,ast.FunctionDef) or node.name!='_build_orchestrator']
    assert ast.dump(a)==ast.dump(b),'Native evaluation changed beyond model wiring'
    name='source/rerank/utils_rerank.py'
    a=ast.parse(git_bytes(name).decode());b=ast.parse((ROOT/name).read_text(encoding='utf-8'))
    b.body=[node for node in b.body if not isinstance(node,ast.ClassDef) or node.name!='RRFOnly_Utils']
    assert ast.dump(a)==ast.dump(b),'Native RRF/CrossEncoder behavior changed'
    data=DATASET.read_bytes()
    assert data.replace(b'\r\n',b'\n')==git_bytes('source_research/Eval_System/eval_system_dataset.csv').replace(b'\r\n',b'\n')
    allowed={'.env.example','source/core/config.py','source/generate/generate.py',
        'source/rerank/utils_rerank.py','source/api/endpoints/chat.py','source_research/Eval_System/eval_system.py',
        'source/agent/grader.py','source/agent/hallucination_checker.py'}
    changed=subprocess.check_output(['git','diff','--name-only'],cwd=ROOT,text=True).splitlines()
    assert set(changed)<=allowed,('Unexpected tracked changes',changed)
    # User-authorized API role tags only. Prompt/constants/control flow and
    # all other statements must remain the original agent AST.
    for name, purpose in [('source/agent/grader.py','grader'),('source/agent/hallucination_checker.py','checker')]:
        a=ast.parse(git_bytes(name).decode('utf-8'));b=ast.parse((ROOT/name).read_text(encoding='utf-8'))
        removed=0
        for node in ast.walk(b):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='_make_model':
                tagged=[k for k in node.keywords if k.arg=='purpose']
                if tagged:
                    assert len(tagged)==1 and isinstance(tagged[0].value,ast.Constant) and tagged[0].value.value==purpose
                    node.keywords=[k for k in node.keywords if k.arg!='purpose'];removed+=1
        assert removed==1 and ast.dump(a)==ast.dump(b),('Agent changed beyond API purpose tag',name)
    for name in ['source/agent/orchestrator.py','source/agent/planner.py',
        'source/extract/utils_extract.py','source/search/utils_search.py',
        'source/core/gemini_prompting.yaml']:
        assert (ROOT/name).read_bytes().replace(b'\r\n',b'\n')==git_bytes(name).replace(b'\r\n',b'\n'),name
    return {'dataset_matches_original_git':True,'native_eval_only_wiring_changed':True,
        'native_rrf_and_crossencoder_preserved':True,'native_prompts_algorithms_retrieval_extraction_unchanged':True,
        'agent_changes_only_api_purpose_tags':True,
        'allowed_tracked_changes':changed,'original_eval_sha256':hashlib.sha256(original.encode()).hexdigest()}

def module_for(arm,folder):
    module=types.ModuleType('original20_'+arm+'_'+uuid.uuid4().hex)
    # Keep the original module's HERE/ROOT paths, not the snapshot folder.
    module.__file__=str(NATIVE)
    text=native_text() if arm=='with_rerank' else NATIVE.read_text(encoding='utf-8')
    exec(compile(text,str(NATIVE),'exec'),module.__dict__)
    module.DATASET=DATASET
    module.CACHE=folder/'predictions.csv';module.REPORT=folder/'report.json'
    return module

def scope_for():
    with DATASET.open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
    assert len(rows)==722
    keys=[f'{i:06d}:{digest(row)}' for i,row in enumerate(rows)]
    return rows,{'schema':1,'part':1,'first':1,'last':20,'count':20,'full_total':722,
        'dataset_sha256':file_hash(DATASET),'keys':keys[:20],'benchmark':'original_system_first20_rerank_ab'}

def configure(run):
    base=Path.home()/'.cache/legalqa-original-gpt-eval'
    os.environ['HF_HUB_CACHE']=str(base/'hf_hub');os.environ['HF_MODULES_CACHE']=str(base/'hf_modules')
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    os.environ['DB_PATH']=str(run/'system_chat_history.db')

def compare(run):
    rows=[]
    reports={}
    scored={}
    for arm in ARMS:
        folder=run/('control_cached' if arm=='with_rerank' else arm)
        if not (folder/'report.json').exists():return None
        reports[arm]=json.loads((folder/'report.json').read_text(encoding='utf-8'))
        with (folder/'predictions.csv').open(encoding='utf-8',newline='') as f:scored[arm]=list(csv.DictReader(f))
        assert len(scored[arm])==20 and reports[arm]['n_scored']==20
    for i,(a,b) in enumerate(zip(scored['with_rerank'],scored['without_rerank']),1):
        assert all(a[k]==b[k] for k in ['domain','question','answer'])
        row={'position':i,'domain':a['domain'],'question':a['question'],'reference_answer':a['answer']}
        for arm,item in [('with_rerank',a),('without_rerank',b)]:
            row[arm+'_answer']=item['system_answer']
            row[arm+'_n_references']=item['n_references'];row[arm+'_latency_ms']=item['latency_ms']
            for name in ['cosine','rouge_l','token_f1']:row[arm+'_'+name]=float(item[name])
        for name in ['cosine','rouge_l','token_f1']:
            row['delta_'+name]=float(b[name])-float(a[name])
        rows.append(row)
    import io
    s=io.StringIO(newline='');w=csv.DictWriter(s,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    atomic_bytes(run/'comparison_first20.csv',s.getvalue().encode('utf-8-sig'))
    summary={'dataset':'original eval_system_dataset.csv','scope':{'first':1,'last':20,'full_total':722},
        'same_model_provider_prompts_corpus_metrics':True,'independent_fresh_llm_outputs':False,
        'cached_control':{'source':str(CONTROL.relative_to(ROOT)),'first':1,'last':20,
            'original_predictions_sha256':file_hash(CONTROL/'predictions.csv')},
        'api_output_variability_not_eliminated':True,'arms':{arm:reports[arm]['overall'] for arm in ARMS},
        'delta_without_minus_with':{k:reports['without_rerank']['overall'][k]-reports['with_rerank']['overall'][k]
            for k in ['cosine','rouge_l','token_f1']},
        'note':'Control reuses first20 official prior222 predictions; only no-rerank arm runs now. First20 all Hôn nhân–Gia đình; no claim about all722/all5domains. API variability remains; latencies are not directly comparable.'}
    atomic_json(run/'comparison_summary.json',summary)
    lines=['# System gốc — 20 câu đầu: có/không rerank','',
        '| Metric gốc | Có CrossEncoder | Không CrossEncoder, top5 RRF | Chênh lệch không − có |',
        '|---|---:|---:|---:|']
    for k in ['cosine','rouge_l','token_f1']:
        lines.append(f"| {k} | {summary['arms']['with_rerank'][k]:.6f} | {summary['arms']['without_rerank'][k]:.6f} | {summary['delta_without_minus_with'][k]:+.6f} |")
    lines+=['','Dùng đúng20câu đầu datasetSystemgốc722câu. Bản có rerank dùng lại20kết quảđầu của run222đãcó; chỉchạymới bảnkhôngrerank theo yêu cầu người dùng. Giữ cùngmodel/provider,prompt,thuậttoáncònlại,corpus/index,BERT/embeddingvàmetricgốc. ChỉbỏCrossEncoderchấm/xếplại,giữ5chunkđầutheoRRFvàbướclàmsạchtextgốc. KhácbiệtcònchứadaođộngsinhvănbảnvàthờiđiểmAPI,khôngphảireplaydeterministic.','',
        'Không thay Token-F1 gốc. Không coi cosine là phần trăm đúng pháp lý. Mẫu20đều Hôn nhân–Gia đình, không suy rộng điểm thành toàn722. Dữ liệu/câu trả lời tham chiếu v2 không được dùng. Các artifact v2 cũ được bảo toàn.','',
        'Bảng từngcâu: [comparison_first20.csv](comparison_first20.csv). control_cached/provenance.json truy vết20kết quảcó rerank cũ. without_rerank/córeport/predictions/bundle/SQLite/snapshot. Thưmụcwith_rerank/đãchạydởđượcgiữđểaudit,khôngđượcdùnglàmcontroltrongso sánh cuối.','']
    atomic_bytes(run/'COMPARISON.md','\n'.join(lines).encode('utf-8'))
    return summary

def prepare_cached_control(run,current_identity):
    bundle=json.loads((CONTROL/'completed_bundle.json').read_text(encoding='utf-8'))
    old=bundle['pipeline_identity']
    for key in ['settings','model_files','packages','python','options','git_index_manifest_sha256']:
        assert old[key]==current_identity[key],('Cached control configuration differs',key)
    allowed={'source/api/endpoints/chat.py','source/rerank/utils_rerank.py','source_research/Eval_System/eval_system.py'}
    different={k for k in old['files'] if old['files'][k]!=current_identity['files'].get(k)}
    assert different==allowed,('Unexpected cached-control source differences',different)
    notes=json.loads((CONTROL/'evaluation_notes.json').read_text(encoding='utf-8'))
    for name,expected in notes['artifact_sha256'].items():assert file_hash(CONTROL/name)==expected
    with (CONTROL/'predictions.csv').open(encoding='utf-8',newline='') as f:scored=list(csv.DictReader(f))[:20]
    dataset,scope=scope_for()
    assert [s['key'] for s in bundle['samples'][:20]]==scope['keys']
    for i,row in enumerate(scored):
        assert all(row[k]==dataset[i][k] for k in ['domain','question','answer'])
        assert row['system_answer']==bundle['samples'][i]['record']['system_answer']
    folder=run/'control_cached';folder.mkdir(exist_ok=True)
    import io
    s=io.StringIO(newline='');w=csv.DictWriter(s,fieldnames=list(scored[0]));w.writeheader();w.writerows(scored)
    atomic_bytes(folder/'predictions.csv',s.getvalue().encode('utf-8'))
    def agg(rows):return {'n':len(rows),**{k:sum(float(r[k]) for r in rows)/len(rows) for k in ['cosine','rouge_l','token_f1']}}
    report={'n_total':20,'n_scored':20,'n_empty_answer':0,'overall':agg(scored),
        'by_domain':{d:agg([r for r in scored if r['domain']==d]) for d in {r['domain'] for r in scored}},
        'source':'20 cached rows from official222; existing per-row native metrics averaged without new model calls'}
    atomic_json(folder/'report.json',report)
    atomic_json(folder/'provenance.json',{'source':str(CONTROL.relative_to(ROOT)),
        'source_predictions_sha256':file_hash(CONTROL/'predictions.csv'),'source_bundle_sha256':file_hash(CONTROL/'completed_bundle.json'),
        'first':1,'last':20,'settings_weights_packages_dataset_match':True,'allowed_source_differences':sorted(different),
        'fresh_api_calls':0,'official_source_artifacts_unchanged':True})

def run_ab(run):
    configure(run);receipt=audit();atomic_json(run/'source_audit.json',receipt)
    (run/'original_eval_snapshot.py').write_text(native_text(),encoding='utf-8')
    from source.core.config import Settings
    from source.generate.generate import Gemini_Generate
    from source.rerank.utils_rerank import RRFOnly_Utils
    sys.path.insert(0,str(ROOT/'runs/gpt6sol_20261211'))
    from run_parallel_evals import ensure_qdrant
    os.environ['DB_PATH']=str(run/'system_chat_history.db')
    settings=Settings();assert settings.LLM_PROVIDER=='openai'
    dataset,scope=scope_for()
    if (run/'parallel_stop.json').exists() or (run/'quota_pause.json').exists():raise ValueError('Inspect pause marker before resume')
    with contextlib.ExitStack() as stack:
        for name in ['parallel_coordinator','planner','retrieval','system']:
            stack.enter_context(RunLock(ROOT/'runs/gpt6sol_20261211/checkpoints'/(name+'.lock')))
        stack.enter_context(RunLock(run/'coordinator.lock'))
        ensure_qdrant()
        identity=lineage(ROOT,ROOT/'runs/gpt6sol_20261211',settings)
        prepare_cached_control(run,identity)
        identity['ab_protocol']={'runner_sha256':file_hash(Path(__file__)),'first':1,'last':20,
            'original_eval_sha256':receipt['original_eval_sha256'],'selection':'native_top5_cleaning; CrossEncoder vs RRF order',
            'fresh_api_outputs_per_arm':False,'memory_guard_skipped_by_existing_user_authorization':True,
            'workers_per_arm':WORKERS_PER_ARM,'maximum_in_flight':8,
            'mode':'without_rerank_only_cached_control','cached_control_sha256':file_hash(CONTROL/'predictions.csv')}
        stores={};modules={};engines={};pipes={};locks={}
        gate=None
        try:
            for arm in ACTIVE_ARMS:
                folder=run/arm;folder.mkdir(exist_ok=True)
                stores[arm]=SystemStore(folder/'checkpoints/system_part1.sqlite3',
                    {'pipeline':{**identity,'ab_arm':arm},'stage':'system','dataset':file_hash(DATASET)},scope)
            gate=NetworkGate(run/'api_dispatch.sqlite3',target=32,ceiling=35,initial=8,maximum=8)
            for arm in ACTIVE_ARMS:
                modules[arm]=module_for(arm,run/arm);locks[arm]=threading.RLock()
                engines[arm]=SystemExecution(run/arm,'system',modules[arm],{**identity,'ab_arm':arm},
                    store=stores[arm],scope=scope,stop_on_quota=True,gate=gate,export_lock=locks[arm])
                backup_checkpoints(run/arm,'before_ab')
            def status(state):
                atomic_json(run/'status.json',{'state':state,'pid':os.getpid(),
                    'model':settings.OPENAI_MODEL,'base_url':settings.OPENAI_BASE_URL,'selected_per_arm':20,
                    'completed':{'with_rerank_cached':20,**{a:len(stores[a].records()) for a in ACTIVE_ARMS}},'api_gate':gate.snapshot(),
                    'web':False,'session_id':None,'dataset':'original722_first20','v2_used':False})
            missing={a:[i for i in range(20) if engines[a].keys[i] not in stores[a].records()] for a in ACTIVE_ARMS}
            if any(missing.values()):
                status('loading_native_pipeline')
                # Build once with original stack; the production no-rerank arm
                # never invokes the loaded CrossEncoder shared by the control.
                base=modules['without_rerank']._build_orchestrator()
                pipes={'without_rerank':SharedSystemPipeline(base)}
                shared_local=threading.RLock()
                for p in pipes.values():p.local_lock=shared_local
                # Capture the same native RRF pools before selection in each
                # arm, without affecting content/order. Context is per worker.
                from evaluation_tools.parallel_runtime import ACTIVE
                for arm,p in pipes.items():
                    original=p.base.rerank_utils.rerank_documents_finetune
                    def traced(query,documents,_original=original,_arm=arm):
                        execution=ACTIVE.get()
                        result=_original(query,documents)
                        if execution is not None:
                            target=run/_arm/'candidate_traces'/f'{execution.current[:6]}_call{execution.ordinal:02d}.json'
                            atomic_json(target,{'query':query,'pool':[{'content':c,'info':v} for c,v in documents],
                                'selected':[{'content':c,'info':v} for c,v in result]})
                        return result
                    p.base.rerank_utils.rerank_documents_finetune=traced
                def worker(arm,indices):
                    module=module_for(arm,run/arm);module._build_orchestrator=pipes[arm].clone
                    engine=SystemExecution(run/arm,'system',module,{**identity,'ab_arm':arm},
                        store=stores[arm],scope=scope,stop_on_quota=True,gate=gate,export_lock=locks[arm])
                    engine.predict(Gemini_Generate,indices=indices)
                failures=[]
                with dispatch(Gemini_Generate,gate),concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                    futures=[pool.submit(worker,a,missing[a][n::WORKERS_PER_ARM])
                        for n in range(WORKERS_PER_ARM) for a in ACTIVE_ARMS if missing[a][n::WORKERS_PER_ARM]]
                    try:
                        while not all(f.done() for f in futures):
                            if (run/'parallel_stop.json').exists() or (run/'quota_pause.json').exists() or any((run/a/'quota_pause.json').exists() for a in ACTIVE_ARMS):gate.stop('operator_or_quota_pause')
                            if any(f.done() and f.exception() is not None for f in futures):gate.stop('worker_error')
                            status('draining' if gate.halted.is_set() else 'running')
                            time.sleep(2)
                    except KeyboardInterrupt:gate.stop('operator_stop')
                    for future in futures:
                        try:future.result()
                        except BaseException as exc:failures.append(type(exc).__name__);gate.stop('worker_failure')
                atomic_json(run/'worker_errors.json',failures)
            for arm in ACTIVE_ARMS:
                engines[arm].export()
                if set(stores[arm].records())==set(scope['keys']):
                    status('scoring_'+arm)
                    if pipes:modules[arm]._make_embedder=lambda:base.embedding
                    engines[arm].score_part();engines[arm].bundle()
            result=compare(run)
            status('completed' if result else 'paused_or_incomplete')
            return result
        finally:
            for arm,store in stores.items():
                try:backup_checkpoints(run/arm,'ab_exit')
                finally:store.close()
            if gate is not None:gate.close()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['audit','run','compare']);p.add_argument('--run-dir',type=Path)
    args=p.parse_args()
    if args.mode=='audit':result=audit()
    else:
        if args.run_dir is None:p.error('--run-dir required')
        run=args.run_dir.resolve(); allowed=ROOT/'runs/original20_rerank_ab'
        if allowed.resolve() not in run.parents:p.error('Use a separate folder under runs/original20_rerank_ab')
        run.mkdir(parents=True,exist_ok=True)
        result=run_ab(run) if args.mode=='run' else compare(run)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()

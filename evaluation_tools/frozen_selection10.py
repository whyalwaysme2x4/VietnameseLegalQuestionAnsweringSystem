"""Controlled source-selection experiment, isolated from production benchmarks."""
from __future__ import annotations
import argparse
import collections
import contextlib
import copy
import csv
from datetime import datetime, timezone
import gc
import importlib.util
import io
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation_tools import sonnet55_original_full as suite
from evaluation_tools.checkpoint_runtime import RunLock, atomic_json, atomic_bytes, digest, file_hash, unpack
from evaluation_tools.parallel_runtime import NetworkGate, backup_checkpoints, dispatch, ACTIVE
from evaluation_tools.system_runtime import SystemExecution, SystemStore, SharedSystemPipeline
from evaluation_tools.api_connection_retry import ConnectionRetry

RUN = ROOT/'runs/sonnet55_frozen_selection_ab10_20261214'
BASE = ROOT/'runs/sonnet55_native_failure10_20261214'
POSITIONS = [10,11,13,26,35,37,41,42,43,44]
ARMS = ('cross_top5','rrf_top5','union_top5')


def clean(text):
    for a,b in [('_',' '),(' .','.'),(' ,',','),(' !','!'),(' ?','?'),(' :',':'),(' ;',';')]:
        text=text.replace(a,b)
    return text


def chosen_indices(candidates,arm,cross_top5_indices=None):
    assert arm in ARMS and candidates
    cross=(list(cross_top5_indices) if cross_top5_indices is not None else
           sorted(range(len(candidates)),key=lambda i:candidates[i]['cross_score'],reverse=True)[:5])
    assert len(cross)==len(set(cross)) and all(0<=i<len(candidates) for i in cross)
    rrf=list(range(min(5,len(candidates))))
    if arm=='cross_top5':return cross
    if arm=='rrf_top5':return rrf
    return list(dict.fromkeys(rrf+cross))  # RRF first; same-pool index deduplication.


def selected_documents(round_data,arm):
    docs=round_data['candidates'];result=[]
    for i in chosen_indices(docs,arm,round_data.get('cross_top5_indices')):
        d=docs[i]
        score=d['cross_score'] if arm=='cross_top5' else d['rrf_score']
        result.append((clean(d['content']),{'score':score,'doc_metadata':copy.deepcopy(d['metadata'])}))
    return result


def load_saved_case(n):
    from source.function.utils_shared import clean_code_fence_safe,clean_generated_queries
    path=BASE/'cases'/f'question_{n}'/'checkpoints/system.sqlite3'
    db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    try:
        assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
        assert db.execute('select count(*) from samples where completed=1').fetchone()[0]==1
        calls=dict(db.execute('select ordinal,response from calls where active=1 order by ordinal'))
        raw_plan=json.loads(clean_code_fence_safe(calls[0]))
        events=[json.loads(v) for (v,) in db.execute('select payload from events order by id')]
        plan_event=next(e for e in events if e.get('type')=='plan')
        from source.agent.schemas import Plan
        plan=Plan(**{k:plan_event.get(k,raw_plan.get(k)) for k in Plan.model_fields
                     if k in plan_event or k in raw_plan}).model_dump()
        starts=[e for e in events if e.get('type')=='retrieve_start']
        steps=db.execute("select ordinal,end_ordinal,value from steps where name='rag_retrieve_rerank' and active=1 order by ordinal").fetchall()
        assert len(starts)==len(steps) and len(starts) in (1,2)
        rounds=[]
        for start,(ordinal,end,value) in zip(starts,steps):
            rounds.append({'iteration':start['iteration'],'query':start['query'],'entities':start.get('entities'),
                'queries':[start['query']]+clean_generated_queries(calls[ordinal].strip().split('\n')),
                'recorded_top5':unpack(json.loads(value))})
        assert len({r['query'] for r in rounds})==len(rounds),'Ambiguous repeated query trajectory'
        return {'position':n,'plan':plan,'rounds':rounds,'source_checkpoint_sha256':file_hash(path)}
    finally:db.close()


def prepare():
    RUN.mkdir(exist_ok=True)
    with contextlib.ExitStack() as locks:
        locks.enter_context(RunLock(RUN/'preparation.lock'))
        locks.enter_context(RunLock(suite.RUN/'coordinator.lock'))
        for name in ['parallel_coordinator','planner','retrieval','system']:
            locks.enter_context(RunLock(ROOT/'runs/gpt6sol_20261211/checkpoints'/(name+'.lock')))
        return prepare_locked()


def prepare_locked():
    """Reuse verified frozen pools, reconstruct missing ones, never call LLM."""
    RUN.mkdir(exist_ok=True);suite.configure(RUN)
    audit=suite.native_audit();atomic_json(RUN/'source_audit.json',audit)
    def status(state,**extra):atomic_json(RUN/'preparation_status.json',{'state':state,'pid':os.getpid(),'updated_utc':suite.now(),**extra})
    original_connect=socket.socket.connect
    def local_only(sock,address):
        if isinstance(address,tuple) and address[0] not in ('127.0.0.1','::1','localhost'):
            raise RuntimeError('No external network during freezing')
        return original_connect(sock,address)
    socket.socket.connect=local_only
    import torch
    torch.set_num_threads(1)
    from source.core.config import Settings
    from source.model.embedding_model import Sentences_Transformer_Embedding
    from source.data.vectordb.qdrant import Qdrant_Vector
    from source.search.utils_search import Qdrant_Utils
    from source.rerank.utils_rerank import Rerank_Utils
    from pyvi import ViTokenizer
    settings=Settings()
    assert settings.OPENAI_MODEL=='claude-sonnet-5-5' and settings.LLM_PROVIDER=='openai'
    catalog_path=RUN/'frozen/catalog.json'
    if catalog_path.exists():
        catalog=json.loads(catalog_path.read_text(encoding='utf-8'))
        assert catalog['source_audit_sha256']==digest(audit)
        for name,sha in catalog['files'].items():assert file_hash(RUN/name)==sha
        status('completed',cases=10,pools=catalog['pools'],reused_existing_catalog=True)
        return
    status('reading_original_trajectories')
    cases=[load_saved_case(n) for n in POSITIONS];files={};pending=[]
    for case in cases:
        for r in case['rounds']:
            n,i=case['position'],r['iteration'];path=RUN/'frozen'/f'question_{n}_round{i}.json'
            verified=BASE/'refusal_diagnosis'/f'case_{n}_round{i}_scored.json'
            if path.exists():
                saved=json.loads(path.read_text(encoding='utf-8'))
                assert all(saved[k]==r[k] for k in ['query','queries','entities'])
            elif verified.exists():
                saved=json.loads(verified.read_text(encoding='utf-8'))
                assert all(saved[k]==r[k] for k in ['query','queries','entities'])
                assert saved['native_top5_ids_replay_match'] and saved['top5_max_score_delta']==0
                atomic_json(path,{'query':r['query'],'queries':r['queries'],'entities':r['entities'],
                    'candidates':saved['candidates'],'verified_top5':r['recorded_top5'],
                    'top5_replay_max_score_delta':0,'reused_diagnostic':str(verified.relative_to(ROOT))})
            else:pending.append((n,r,path))
    if pending:
        status('loading_embedding',missing_pools=len(pending))
        suite.ensure_index()
        embedding=Sentences_Transformer_Embedding(settings)
        search=Qdrant_Utils(Qdrant_Vector(settings,embedding));fusion=Rerank_Utils.__new__(Rerank_Utils)
        for n,r,path in pending:
            raw=path.with_name(path.stem+'_raw.json')
            if raw.exists():continue
            status('reconstructing_pool',position=n,iteration=r['iteration'])
            filt=search.build_metadata_filter(r['entities']) if r['entities'] else None
            hits=[search.search_documents(ViTokenizer.tokenize(q),filter=filt) for q in r['queries']]
            pool=fusion.reciprocal_rank_fusion(hits)
            atomic_json(raw,{'query':r['query'],'queries':r['queries'],'entities':r['entities'],
                'candidates':[{'rrf_rank':i+1,'rrf_score':info['score'],'content':text,'metadata':info['doc_metadata']}
                              for i,(text,info) in enumerate(pool)]})
        del embedding,search,fusion
        gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
        # Native CrossEncoder top5 was already checkpointed for every round.
        # Freeze that exact ranking; no need to rescore all50 candidates.
        for n,r,path in pending:
            status('freezing_checkpoint_cross_top5',position=n,iteration=r['iteration'])
            saved=json.loads(path.with_name(path.stem+'_raw.json').read_text(encoding='utf-8'))
            docs=saved['candidates']
            lookup={clean(d['content']):i for i,d in enumerate(docs)}
            assert len(lookup)==len(docs)
            indices=[]
            for d in docs:d['cross_score']=None
            for text,info in r['recorded_top5']:
                assert text in lookup,'Saved CrossEncoder top5 missing from reconstructed pool'
                i=lookup[text];assert docs[i]['metadata'].get('_id')==info['doc_metadata'].get('_id')
                docs[i]['cross_score']=info['score'];indices.append(i)
            saved['cross_top5_indices']=indices
            selected=selected_documents(saved,'cross_top5')
            assert [info['doc_metadata'].get('_id') for _,info in selected]==[info['doc_metadata'].get('_id') for _,info in r['recorded_top5']]
            assert [text for text,_ in selected]==[text for text,_ in r['recorded_top5']]
            delta=max(abs(a[1]['score']-b[1]['score']) for a,b in zip(selected,r['recorded_top5']))
            assert delta<1e-6
            saved.update(verified_top5=r['recorded_top5'],top5_replay_max_score_delta=delta,
                cross_top5_frozen_from_native_checkpoint=True,unselected_cross_scores_not_recomputed=True)
            atomic_json(path,saved)
    for case in cases:
        round_files=[]
        for r in case['rounds']:
            path=RUN/'frozen'/f"question_{case['position']}_round{r['iteration']}.json"
            frozen=json.loads(path.read_text(encoding='utf-8'))
            for arm in ARMS:
                chosen=chosen_indices(frozen['candidates'],arm,frozen.get('cross_top5_indices'))
                assert len(chosen)==len(set(chosen)) and len(chosen)<=10
                if arm=='union_top5':
                    assert set(chosen_indices(frozen['candidates'],'cross_top5',frozen.get('cross_top5_indices')))<=set(chosen)
                    assert set(chosen_indices(frozen['candidates'],'rrf_top5',frozen.get('cross_top5_indices')))<=set(chosen)
            name=str(path.relative_to(RUN));files[name]=file_hash(path);round_files.append(name)
        case_path=RUN/'frozen'/f"question_{case['position']}.json"
        atomic_json(case_path,{'position':case['position'],'plan':case['plan'],
            'source_checkpoint_sha256':case['source_checkpoint_sha256'],'round_files':round_files})
        files[str(case_path.relative_to(RUN))]=file_hash(case_path)
    atomic_json(catalog_path,{'positions':POSITIONS,'arms':ARMS,'files':files,'pools':sum(len(c['rounds']) for c in cases),
        'source_audit_sha256':digest(audit),'policy':'Fixed original Plan/queries/variants/filters/pools; fresh downstream across all arms; no new retrieval feedback queries.',
        'round_limit':'Historical available trajectory length per sample; native early-stop/best-score logic retained.',
        'historical_full_pool_receipt_available':False,'baseline_cross_top5_verified':True})
    status('completed',cases=10,pools=sum(len(c['rounds']) for c in cases))


class FixedPlanner:
    def __init__(self,plan):self.saved=plan
    def plan(self,*args,**kwargs):return self.saved.model_copy(deep=True)


class FixedFeedbackGrader:
    """Only freeze next retrieval query; preserve native grade/decision/threshold."""
    def __init__(self,native,rounds,receipt):
        self.native=native;self.rounds=rounds;self.index=0;self.threshold=native.threshold;self.receipt=receipt
    def grade(self,query,snippets):
        index=self.index;self.index+=1
        assert query==self.rounds[index]['query']
        result=self.native.grade(query,snippets)
        if index+1<len(self.rounds):
            fixed=self.rounds[index+1]['query']
            self.receipt(index+1,result.suggested_query,fixed)
            return result.model_copy(update={'suggested_query':fixed})
        return result


def frozen_clone(pipeline,case,rounds,arm,folder):
    from source.agent.schemas import Plan
    orch=pipeline.clone()
    orch.planner=FixedPlanner(Plan(**case['plan']))
    orch.max_iterations=len(rounds)
    def feedback(iteration,generated,fixed):
        atomic_json(folder/'frozen_feedback'/f'round{iteration}.json',{'iteration':iteration,
            'generated_suggested_query':generated,'used_frozen_next_query':fixed,'experimental_control':True})
    orch.grader=FixedFeedbackGrader(copy.copy(pipeline.base.grader),rounds,feedback)
    def retrieve(query,entities):
        matches=[(i,r) for i,r in enumerate(rounds,1) if r['query']==query]
        assert len(matches)==1,'Retrieval escaped frozen trajectory'
        i,r=matches[0]
        assert (entities or {})==(r['entities'] or {})
        docs=selected_documents(r,arm)
        atomic_json(folder/'selection_receipts'/f'round{i}.json',{'arm':arm,'iteration':i,
            'query':query,'frozen_pool_sha256':digest(r['candidates']),
            'selected_pool_indices':chosen_indices(r['candidates'],arm,r.get('cross_top5_indices')),'selected_count':len(docs),
            'selected_ids':[info['doc_metadata'].get('_id') for _,info in docs]})
        return docs
    orch._retrieve_and_rerank=retrieve
    return orch


def experiment_scope(rows,n):
    return {'schema':1,'part':0,'first':n,'last':n,'count':1,'full_total':722,
        'dataset_sha256':file_hash(ROOT/suite.DATA['system']),'keys':[f'{n-1:06d}:{digest(rows[n-1])}'],
        'benchmark':'frozen_selection_ablation_original_system_selected10'}


def write_results():
    all_rows=[];arm_reports={}
    for arm in ARMS:
        rows=[]
        for n in POSITIONS:
            f=RUN/arm/f'question_{n}'/'eval_system_predictions.csv'
            with f.open(encoding='utf-8',newline='') as stream:records=list(csv.DictReader(stream))
            assert len(records)==1
            row={'arm':arm,'position':n,**records[0]};rows.append(row);all_rows.append(row)
        arm_reports[arm]={'n':10,'means':{k:sum(float(r[k]) for r in rows)/10 for k in ['cosine','rouge_l','token_f1']},
            'refusal_positions':[int(r['position']) for r in rows if r['system_answer'].startswith('Xin lỗi bạn')],
            'native_latency_seconds_sum':sum(float(r['latency_ms'])/1000 for r in rows)}
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
    atomic_bytes(RUN/'predictions.csv',stream.getvalue().encode('utf-8'))
    atomic_json(RUN/'comparison.json',{'arms':arm_reports,'sample_count':10,'executions':30,
        'limits':'Selected development failures; fresh stochastic downstream responses; fixed historical retrieval trajectory is not original end-to-end benchmark; union has up to10 sources.'})
    text=['# Cùng query/pool — CrossEncoder5 / RRF5 / hợp top5','','| Nhánh | Cosine | ROUGE-L | Token-F1 gốc | Từ chối |','|---|---:|---:|---:|---|']
    for arm,r in arm_reports.items():
        text.append(f"| {arm} | {r['means']['cosine']:.4f} | {r['means']['rouge_l']:.4f} | {r['means']['token_f1']:.4f} | {r['refusal_positions']} |")
    text+=['','| Câu | Cross Cosine | RRF Cosine | Union Cosine |','|---|---:|---:|---:|']
    for n in POSITIONS:
        scores=[next(float(r['cosine']) for r in all_rows if r['arm']==arm and r['position']==n) for arm in ARMS]
        text.append(f'| {n} | '+' | '.join(f'{v:.4f}' for v in scores)+' |')
    text+=['','Metric System native, không chấm RetrievalPrecision@5 trên10chunk. Queryfeedback bị khóa vào lịch sử để giữ cùng pool; Graderdecision/earlystop/bestiteration và Generator/Checker/parser giữ gốc. Một câu chỉ có1pool trong lịch sử nên cả3nhánh dùng tối đa1vòng. Latency không gồm Planner/expansion/vector/CrossEncoderđãđóngbăng;khôngso trực tiếpvớifullbenchmark. Đây là10mẫu đãdùngchẩnđoán,khôngđạidiện722câu.']
    for r in all_rows:text+=['',f"## {r['arm']} — Câu {r['position']}",'',r['question'],'',r['system_answer']]
    atomic_bytes(RUN/'RESULTS.md','\n'.join(text).encode('utf-8'))


def worker():
    suite.configure(RUN)
    import torch
    torch.set_num_threads(1)
    from source.core.config import Settings
    from source.generate.generate import Gemini_Generate
    settings=Settings()
    assert settings.LLM_PROVIDER=='openai' and settings.OPENAI_MODEL=='claude-sonnet-5-5' and settings.OPENAI_API_KEY
    catalog_path=RUN/'frozen/catalog.json';catalog=json.loads(catalog_path.read_text(encoding='utf-8'))
    assert catalog['source_audit_sha256']==digest(suite.native_audit())
    for name,sha in catalog['files'].items():assert file_hash(RUN/name)==sha
    with contextlib.ExitStack() as stack:
        stack.enter_context(RunLock(RUN/'coordinator.lock'))
        stack.enter_context(RunLock(suite.RUN/'coordinator.lock'))
        for name in ['parallel_coordinator','planner','retrieval','system']:
            stack.enter_context(RunLock(ROOT/'runs/gpt6sol_20261211/checkpoints'/(name+'.lock')))
        suite.ensure_index()
        identity=suite.lineage(ROOT,ROOT/'runs/gpt6sol_20261211',settings)
        previous=json.loads((BASE/'cases/question_10/completed_bundle.json').read_text(encoding='utf-8'))['pipeline_identity']
        for field in ['files','model_files','settings','options','python','packages','git_index_manifest_sha256']:
            assert identity.get(field)==previous.get(field),f'Frozen baseline lineage changed: {field}'
        identity['frozen_experiment']={'catalog_sha256':file_hash(catalog_path),'runner_sha256':file_hash(Path(__file__)),
            'arms':ARMS,'positions':POSITIONS,'fresh_downstream_all_arms':True,'structured_outputs':False,
            'fixed_feedback_queries':True,'round_cap':'historically available1or2','union_order':'rrf5 then unique Cross5'}
        (RUN/'checkpoints').mkdir(exist_ok=True)
        gate=NetworkGate(RUN/'checkpoints/api_dispatch.sqlite3',target=32,ceiling=35,initial=1,maximum=1)
        stack.callback(gate.close)
        with (ROOT/suite.DATA['system']).open(encoding='utf-8',newline='') as f:dataset=list(csv.DictReader(f))
        engines={};case_data={}
        for n in POSITIONS:
            case=json.loads((RUN/'frozen'/f'question_{n}.json').read_text(encoding='utf-8'))
            rounds=[json.loads((RUN/name).read_text(encoding='utf-8')) for name in case['round_files']]
            case_data[n]=(case,rounds)
            for arm in ARMS:
                folder=RUN/arm/f'question_{n}';folder.mkdir(parents=True,exist_ok=True)
                module=suite.module_for('system',folder);scope=experiment_scope(dataset,n)
                arm_identity={**identity,'selection_arm':arm}
                store=SystemStore(folder/'checkpoints/system.sqlite3',{'pipeline':arm_identity,'stage':'system','dataset':file_hash(module.DATASET)},scope)
                stack.callback(store.close)
                engine=SystemExecution(folder,'system',module,arm_identity,store=store,scope=scope,gate=gate,export_lock=threading.RLock(),stop_on_quota=True)
                engines[(arm,n)]=(engine,folder)
        def status(state,**extra):
            atomic_json(RUN/'status.json',{'state':state,'pid':os.getpid(),'model':settings.OPENAI_MODEL,'total':30,
                'completed':sum(len(e.store.records()) for e,_ in engines.values()),
                'by_arm':{a:sum(len(engines[(a,n)][0].store.records()) for n in POSITIONS) for a in ARMS},
                'updated_utc':suite.now(),'api_gate':gate.snapshot(),**extra})
        try:
            status('loading_pipeline')
            base=suite.module_for('system',RUN)._build_orchestrator();pipeline=SharedSystemPipeline(base)
            for (arm,n),(engine,folder) in engines.items():
                case,rounds=case_data[n]
                engine.module._build_orchestrator=lambda a=arm,c=case,r=rounds,f=folder:frozen_clone(pipeline,c,r,a,f)
                engine.module._make_embedder=lambda:base.embedding
            # Rotate arm order by sample to reduce systematic timing/provider drift.
            schedule=[(ARMS[(j+i)%3],n) for i,n in enumerate(POSITIONS) for j in range(3)]
            atomic_json(RUN/'schedule.json',schedule)
            with dispatch(Gemini_Generate,gate,retry_policy=ConnectionRetry(RUN)):
                for arm,n in schedule:
                    engine,folder=engines[(arm,n)]
                    if not engine.store.records():
                        status('running',active_arm=arm,current_question=n)
                        with suite.api_observer(folder/'observations'/str(time.time_ns()),settings):
                            engine.predict(Gemini_Generate,indices=[n-1])
                    if not engine.store.records() or gate.halted.is_set():
                        status('paused_or_incomplete',active_arm=arm,current_question=n)
                        return 75
                    engine.score_part();engine.bundle();backup_checkpoints(folder,'completed')
                    status('running',last_arm=arm,last_question=n)
            write_results();status('completed');return 0
        except BaseException as exc:
            status('interrupted',exception_class=type(exc).__name__);raise
        finally:
            for engine,folder in engines.values():engine.export();backup_checkpoints(folder,'exit')
            backup_checkpoints(RUN,'exit')


def supervise():
    RUN.mkdir(exist_ok=True)
    with (RUN/'runner.stdout.log').open('a',encoding='utf-8') as out,(RUN/'runner.stderr.log').open('a',encoding='utf-8') as err:
        for mode in ['prepare','run']:
            proc=subprocess.Popen([sys.executable,'-X','utf8','-X','faulthandler','-u',str(Path(__file__)),mode],cwd=ROOT,
                env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},stdout=out,stderr=err,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            atomic_json(RUN/'launcher.json',{'phase':mode,'pid':proc.pid,'supervisor_pid':os.getpid(),'updated_utc':suite.now(),'automatic_restart':False})
            code=proc.wait();atomic_json(RUN/(mode+'_exit.json'),{'returncode':code,'exit_hex':hex(code&0xffffffff),'ended_utc':suite.now()})
            if code:return


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','run','supervise']);args=parser.parse_args()
    if args.mode=='supervise':supervise()
    else:
        try:
            if args.mode=='prepare':prepare();code=0
            else:code=worker()
        except BaseException as exc:
            atomic_json(RUN/(args.mode+'_failure.json'),{'exception_class':type(exc).__name__,'updated_utc':suite.now()})
            print('Stopped:',type(exc).__name__,flush=True);code=75
        sys.exit(code)

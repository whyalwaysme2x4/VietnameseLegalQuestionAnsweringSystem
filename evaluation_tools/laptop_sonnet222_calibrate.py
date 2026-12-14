"""Offline execution calibration against native saved rankings and BERT spans."""
from __future__ import annotations
import argparse
import contextlib
import gc
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation_tools import sonnet55_original_full as suite
from evaluation_tools.checkpoint_runtime import atomic_json,file_hash,unpack

RUN=ROOT/'runs/sonnet55_laptop_part1_222_20261214'
FIX=ROOT/'runs/sonnet55_frozen_selection_ab10_20261214/frozen'


def clean(s):
    for a,b in [('_',' '),(' .','.'),(' ,',','),(' !','!'),(' ?','?'),(' :',':'),(' ;',';')]:s=s.replace(a,b)
    return s


def fixtures():
    files=list(FIX.glob('question_*_round*.json'))
    files=[p for p in files if not p.stem.endswith('_raw')]
    longest=max(files,key=lambda p:max(len(x['content']) for x in json.loads(p.read_text(encoding='utf-8'))['candidates']))
    return list(dict.fromkeys([FIX/'question_10_round1.json',FIX/'question_44_round2.json',longest]))


def ranking_check(data,scores):
    expected=data.get('cross_top5_indices')
    if expected is None:expected=sorted(range(len(scores)),key=lambda i:data['candidates'][i]['cross_score'],reverse=True)[:5]
    actual=sorted(range(len(scores)),key=lambda i:float(scores[i]),reverse=True)[:5]
    known=[(i,d['cross_score']) for i,d in enumerate(data['candidates']) if d.get('cross_score') is not None]
    delta=max(abs(float(scores[i])-score) for i,score in known)
    return {'top5_matches':actual==expected,'max_abs_score_delta':delta,'valid':actual==expected and delta<=1e-4,
            'actual_top5_indices':actual,'reference_top5_indices':expected}


def setup(threads):
    suite.configure(RUN)
    import torch
    torch.set_num_threads(threads);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    original=socket.socket.connect
    def local_only(sock,address):
        if isinstance(address,tuple) and address[0] not in ('localhost','127.0.0.1','::1'):
            raise RuntimeError('External network blocked during local calibration')
        return original(sock,address)
    socket.socket.connect=local_only
    return torch


def probe(device,threads,batch):
    out=RUN/'calibration'/f'{device}_t{threads}_b{batch}.json'
    result={'device':device,'threads':threads,'batch':batch,'valid':False,'fixtures':[]}
    try:
        torch=setup(threads)
        from source.core.config import Settings
        from source.model.rerank_model_finetune import RerankModelFinetune
        model=RerankModelFinetune(Settings()).model
        model.model.to(device)
        if device=='cuda':torch.cuda.reset_peak_memory_stats()
        for path in fixtures():
            data=json.loads(path.read_text(encoding='utf-8'))
            pairs=[(data['query'],clean(d['content'])) for d in data['candidates']]
            model.predict(pairs[:1],batch_size=1,show_progress_bar=False)
            if device=='cuda':torch.cuda.synchronize()
            start=time.perf_counter()
            scores=model.predict(pairs,batch_size=batch,show_progress_bar=False)
            if device=='cuda':torch.cuda.synchronize()
            row={'file':path.name,'file_sha256':file_hash(path),'seconds':time.perf_counter()-start,
                 **ranking_check(data,scores)}
            result['fixtures'].append(row)
            atomic_json(RUN/'calibration/progress.json',{'mode':'rerank','config':[device,threads,batch],**row})
        result['valid']=all(r['valid'] for r in result['fixtures'])
        result['total_seconds']=sum(r['seconds'] for r in result['fixtures'])
        result['peak_vram_gib']=torch.cuda.max_memory_allocated()/1024**3 if device=='cuda' else 0
    except BaseException as exc:result['exception_class']=type(exc).__name__
    atomic_json(out,result)
    return 0 if result['valid'] else 76


def bert_check(threads):
    setup(threads)
    from source.core.config import Settings
    from source.model.extract_model import Bert_Extract
    from source.extract.utils_extract import Extract_Information
    model=Extract_Information(Bert_Extract(Settings()))
    checks=[]
    for n in [10,44]:
        path=ROOT/f'runs/sonnet55_native_failure10_20261214/cases/question_{n}/checkpoints/system.sqlite3'
        db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
        saved=db.execute("select value from steps where active=1 and name='bert_extract' order by ordinal limit 1").fetchone()
        docs=db.execute("select value from steps where active=1 and name='rag_retrieve_rerank' order by ordinal limit 1").fetchone()
        query=json.loads((FIX/f'question_{n}_round1.json').read_text(encoding='utf-8'))['query']
        expected=unpack(json.loads(saved[0]));contents=[s.replace('_',' ') for s,_ in unpack(json.loads(docs[0]))]
        start=time.perf_counter();actual=model.predict(contents,query)
        checks.append({'position':n,'spans_exact':actual==expected,'seconds':time.perf_counter()-start})
        db.close()
    atomic_json(RUN/'calibration/bert.json',{'threads':threads,'checks':checks,'valid':all(x['spans_exact'] for x in checks)})


def calibrate():
    (RUN/'calibration').mkdir(parents=True,exist_ok=True)
    atomic_json(RUN/'source_audit.json',suite.native_audit())
    configs=[('cpu',4,32),('cpu',8,32),('cuda',4,1),('cuda',4,2),('cuda',4,4)]
    for device,threads,batch in configs:
        path=RUN/'calibration'/f'{device}_t{threads}_b{batch}.json'
        if path.exists():continue
        atomic_json(RUN/'status.json',{'state':'calibrating','configuration':[device,threads,batch],'updated_utc':suite.now()})
        with (RUN/'calibration/stdout.log').open('a',encoding='utf-8') as out,(RUN/'calibration/stderr.log').open('a',encoding='utf-8') as err:
            proc=subprocess.Popen([sys.executable,'-X','utf8','-X','faulthandler','-u',str(Path(__file__)),'probe',
                '--device',device,'--threads',str(threads),'--batch',str(batch)],cwd=ROOT,stdout=out,stderr=err,
                env={**os.environ,'OMP_NUM_THREADS':str(threads),'MKL_NUM_THREADS':str(threads)},creationflags=subprocess.CREATE_NO_WINDOW)
            try:code=proc.wait(timeout=240)
            except subprocess.TimeoutExpired:proc.kill();code=proc.wait()
        if not path.exists():atomic_json(path,{'valid':False,'device':device,'threads':threads,'batch':batch,'exit_code':code})
    results=[json.loads((RUN/'calibration'/f'{d}_t{t}_b{b}.json').read_text(encoding='utf-8')) for d,t,b in configs]
    valid=[x for x in results if x['valid']]
    if not valid:raise RuntimeError('No execution configuration reproduced native top5')
    best=min(valid,key=lambda x:x['total_seconds'])
    cpu=min((x for x in valid if x['device']=='cpu'),key=lambda x:x['total_seconds'],default=None)
    threads=cpu['threads'] if cpu else 4
    path=RUN/'calibration/bert.json'
    if not path.exists():
        with (RUN/'calibration/stdout.log').open('a',encoding='utf-8') as out,(RUN/'calibration/stderr.log').open('a',encoding='utf-8') as err:
            subprocess.run([sys.executable,'-X','utf8','-u',str(Path(__file__)),'bert','--threads',str(threads)],
                cwd=ROOT,stdout=out,stderr=err,check=True,timeout=180,creationflags=subprocess.CREATE_NO_WINDOW)
    bert=json.loads(path.read_text(encoding='utf-8'));assert bert['valid'],'BERT span mismatch'
    profile={'schema':1,'rerank_device':best['device'],'rerank_batch':best['batch'],'cpu_threads':threads,
        'rerank_fp32':True,'bert_device':'cpu','embedding_device':'cuda','question_workers':4,'api_initial':4,'api_maximum':6,
        'target_rpm':32,'ceiling_per_60s':35,'tf32':False,'max_length_unchanged':True,
        'source_audit_sha256':file_hash(RUN/'source_audit.json'),'calibration_results':results,'bert_check':bert,
        'calibration_script_sha256':file_hash(Path(__file__))}
    atomic_json(RUN/'execution_profile.json',profile)
    atomic_json(RUN/'status.json',{'state':'calibration_completed','profile':{k:profile[k] for k in ['rerank_device','rerank_batch','cpu_threads']},'updated_utc':suite.now()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['calibrate','probe','bert']);p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=4);p.add_argument('--batch',type=int,default=32);a=p.parse_args()
    if a.mode=='probe':sys.exit(probe(a.device,a.threads,a.batch))
    elif a.mode=='bert':bert_check(a.threads)
    else:calibrate()

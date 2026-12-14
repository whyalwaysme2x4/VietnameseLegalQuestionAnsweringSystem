"""Read-only completed snapshot; native metrics, no LLM calls/pause."""
import argparse
import contextlib
from pathlib import Path
import ctypes
from datetime import datetime,timezone,timedelta
import json
import os
import socket
import sqlite3
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation_tools import sonnet55_original_full as suite
from evaluation_tools.checkpoint_runtime import RunLock,atomic_json,atomic_bytes,digest,file_hash
RUN=ROOT/'runs/sonnet55_laptop_part1_222_20261214'


def main(device='cpu',batch_size=2,threads=2):
    stamp=datetime.now(timezone(timedelta(hours=7)))
    out=RUN/'score_snapshots'/stamp.strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True)
    atomic_json(RUN/'latest_score_snapshot.json',{'folder':str(out),'state':'snapshotting'})
    db=sqlite3.connect((RUN/'checkpoints/system_part1.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)
    try:
        db.execute('begin')
        records=db.execute('select key,value from samples where completed=1 order by key').fetchall()
        identity=db.execute("select value from meta where key='identity_hash'").fetchone()[0]
        replay=json.loads(db.execute("select value from meta where key='partial_replay_samples'").fetchone()[0])
    finally:db.close()
    rows=[{'position':int(key.split(':')[0])+1,'sample_key':key,**json.loads(value)} for key,value in records]
    assert rows and len({x['question'] for x in rows})==len(rows),'Native question-merge needs unique questions for this snapshot'
    runner_state=json.loads((RUN/'status.json').read_text(encoding='utf-8'))['state']
    atomic_json(out/'input_records.json',rows)
    atomic_json(out/'snapshot.json',{'created_bangkok':stamp.isoformat(),'n':len(rows),'positions':[x['position'] for x in rows],
        'records_sha256':digest(rows),'source_identity_hash':json.loads(identity),'runner_state_at_snapshot':runner_state,
        'scorer_did_not_stop_runner':True,
        'metric_execution':f'native scorer; same embedding checkpoint/FP32; {device}/threads{threads}/batch{batch_size}',
        'partial_replay_samples':replay,'latency_note':'Native reported latency includes queue/gate and may include replay. Positions1/2 imported from canonical CPU run; not all timings are fresh GPU execution.'})
    if os.name=='nt':ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
    os.environ['TORCH_DEVICE']=device;os.environ['OMP_NUM_THREADS']=str(threads);os.environ['MKL_NUM_THREADS']=str(threads)
    suite.configure(out)
    original_connect=socket.socket.connect
    def local_only(sock,address):
        if isinstance(address,tuple) and address[0] not in ('localhost','127.0.0.1','::1'):raise RuntimeError('No external API in native snapshot scoring')
        return original_connect(sock,address)
    socket.socket.connect=local_only
    import torch
    torch.set_num_threads(threads);torch.set_num_interop_threads(1)
    if device=='cuda':assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    module=suite.module_for('system',out);original_embedder=module._make_embedder
    def embedder():
        result=original_embedder();result.embeddings_bkai.encode_kwargs['batch_size']=batch_size;return result
    module._make_embedder=embedder
    atomic_json(RUN/'latest_score_snapshot.json',{'folder':str(out),'state':'scoring','n':len(rows)})
    report=module.score(module.pd.DataFrame(rows));atomic_json(out/'report.json',report)
    scored=module.pd.read_csv(module.CACHE);assert len(scored)==len(rows)
    scored['seconds']=scored['latency_ms']/1000
    table=['# Điểm snapshot System Sonnet laptop','',f'Thời điểm chốt: {stamp.isoformat()}, {len(rows)} câu hoàn tất. Runner: {runner_state}.',
        '', f'Metric native; Token-F1 gốc; embedding cùng weights, {device} FP32. Thời gian là latency native gồm queue/gate/replay; câu1–2 giữ thời gian CPU từ canonical run.',
        '', '| Câu | Giây | Cosine | ROUGE-L | Token-F1 | Số nguồn |','|---|---:|---:|---:|---:|---:|']
    for _,r in scored.iterrows():table.append(f"| {int(r['position'])} | {r['seconds']:.1f} | {r['cosine']:.4f} | {r['rouge_l']:.4f} | {r['token_f1']:.4f} | {int(r['n_references'])} |")
    m=report['overall'];table+=['',f"Trung bình: Cosine {m['cosine']:.6f}, ROUGE-L {m['rouge_l']:.6f}, Token-F1 {m['token_f1']:.6f}."]
    atomic_bytes(out/'RESULTS.md','\n'.join(table).encode('utf-8'))
    atomic_json(RUN/'latest_score_snapshot.json',{'folder':str(out),'state':'completed','n':len(rows),'report':report,
        'table':str(out/'RESULTS.md'),'predictions':str(module.CACHE),'predictions_sha256':file_hash(module.CACHE)})
    print(json.dumps({'folder':str(out),'n':len(rows),'report':report},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--batch-size',type=int,default=2);p.add_argument('--threads',type=int,default=2);a=p.parse_args()
    assert a.batch_size>0 and a.threads>0
    with contextlib.ExitStack() as stack:
        if a.device=='cuda':
            stack.enter_context(RunLock(RUN/'coordinator.lock'));stack.enter_context(RunLock(suite.RUN/'coordinator.lock'))
            for name in ['parallel_coordinator','planner','retrieval','system']:
                stack.enter_context(RunLock(ROOT/'runs/gpt6sol_20261211/checkpoints'/(name+'.lock')))
        main(a.device,a.batch_size,a.threads)

"""Re-score one unchanged prediction against old/corrected references, offline.

The revision is frozen first; native score formula and embedding weights remain.
"""
import contextlib
import csv
import json
import os
from pathlib import Path
import socket

from evaluation_tools import sonnet55_original_full as suite
from evaluation_tools.checkpoint_runtime import atomic_json,file_hash,digest

ROOT=Path(__file__).resolve().parents[1]
REV=ROOT/'source_research/Eval_System/dataset_revisions/goldfix696_v1'
OUT=ROOT/'runs/sonnet55_union_new13_20261214/goldfix696_scoring'


def main():
    revision=json.loads((REV/'manifest.json').read_text(encoding='utf-8'))
    dataset=ROOT/revision['revised_dataset'];assert file_hash(dataset)==revision['revised_sha256']
    with dataset.open(encoding='utf-8',newline='') as f:gold=list(csv.DictReader(f))[695]
    source=ROOT/'runs/system_722_updated_union168_20261214/mixed_722_scored.csv'
    with source.open(encoding='utf-8-sig',newline='') as f:original=next(x for x in csv.DictReader(f) if x['position']=='696')
    assert original['question']==gold['question'] and original['domain']==gold['domain']
    assert original['answer']==revision['old_reference_answer']
    raw={k:original[k] for k in ['domain','question','answer','system_answer','plan_intent','plan_tool','n_references','latency_ms']}
    for k in ['n_references','latency_ms']:raw[k]=int(raw[k])
    OUT.mkdir(exist_ok=True);suite.configure(OUT)
    os.environ['TORCH_DEVICE']='cpu';os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
    original_connect=socket.socket.connect
    def local_only(sock,address):
        if isinstance(address,tuple) and address[0] not in ('127.0.0.1','localhost','::1'):
            raise RuntimeError('No external network in gold correction scoring')
        return original_connect(sock,address)
    socket.socket.connect=local_only
    import torch
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    module=suite.module_for('system',OUT)
    embedder=module._make_embedder();embedder.embeddings_bkai.encode_kwargs['batch_size']=2
    module._make_embedder=lambda:embedder
    reports={}
    for name,answer in [('old_reference',original['answer']),('corrected_reference',gold['answer'])]:
        row={**raw,'answer':answer};module.CACHE=OUT/(name+'_scored.csv')
        report=module.score(module.pd.DataFrame([row]));reports[name]=report
        atomic_json(OUT/(name+'_report.json'),report)
    assert file_hash(dataset)==revision['revised_sha256']
    result={'position':696,'question_unchanged':True,'prediction_unchanged':True,
        'system_answer_sha256':digest(original['system_answer']),
        'old_reference':reports['old_reference']['overall'],'corrected_reference':reports['corrected_reference']['overall'],
        'revision_manifest_sha256':file_hash(REV/'manifest.json'),'revision_dataset_sha256':file_hash(dataset),
        'scoring':'native cosine, ROUGE-L, original Token-F1; same embedding weights; CPU FP32 threads2 batch2',
        'api_calls':0,'new_generation':False,'only_696_reference_changed':True,
        'does_not_prove_chatbot_improved_or_answer_fully_grounded':True,
        'not_silently_applied_to_previous_722_report':True}
    atomic_json(OUT/'comparison.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

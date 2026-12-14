"""Offline comparison on positions4-13; never substitutes old/partial responses."""
from pathlib import Path
import csv
import json
import sqlite3
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation_tools.checkpoint_runtime import atomic_json,atomic_bytes,file_hash
RUN=ROOT/'runs/gpt62sol_default_sequential4_13_20261213'
PARALLEL=ROOT/'runs/gpt62sol_default_parallel_pilot20_20261213'
METRICS=['cosine','rouge_l','token_f1']


def load_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def read_store(folder):
    with sqlite3.connect((folder/'checkpoints/system_part1.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
        identity=json.loads(db.execute("select value from meta where key='identity'").fetchone()[0])['pipeline']
        partial=json.loads(db.execute("select value from meta where key='partial_replay_samples'").fetchone()[0])
        completed=[k for k, in db.execute('select key from samples where completed=1 order by key')]
        events=[]
        for sample,raw in db.execute('select sample,payload from events order by id'):
            e=json.loads(raw)
            if e.get('type') in ('grade','check','regenerate'):events.append({'position':int(sample.split(':')[0])+1,**e})
    return identity,partial,completed,events


def main():
    status=json.loads((RUN/'status.json').read_text(encoding='utf-8'))
    assert status['state']=='completed' and status['completed']==10
    rows=load_csv(RUN/'predictions.csv');old=load_csv(PARALLEL/'predictions.csv')[:10]
    assert len(rows)==len(old)==10
    identity,partial,completed,events=read_store(RUN)
    other=read_store(PARALLEL)[0]
    for field in ['files','model_files','settings','packages','git_index_manifest_sha256']:
        assert identity.get(field)==other.get(field),('Unexpected source/config difference',field)
    assert all(file_hash(ROOT/name)==sha for name,sha in identity['files'].items())
    scope=json.loads((RUN/'scope.json').read_text(encoding='utf-8'))
    assert completed==scope['keys'] and len(completed)==10
    with sqlite3.connect((RUN/'checkpoints/api_dispatch.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
        assert db.execute('select count(*) from network_attempts where ended is null').fetchone()[0]==0
        request_count=db.execute('select count(*) from network_attempts').fetchone()[0]
    per_question=[];all_metadata=[]
    for position,new,previous in zip(range(4,14),rows,old):
        assert all(new[k]==previous[k] for k in ['question','answer','domain'])
        observations=[]
        for path in (RUN/'observations'/f'question_{position}').rglob('call_*.json'):
            item=json.loads(path.read_text(encoding='utf-8'))
            assert not item.get('reasoning_effort_override_present') and not item.get('thinking_override_present')
            observations.append(item)
        all_metadata.extend(observations)
        per_question.append({'position':position,'question':new['question'],'reference_answer':new['answer'],
            'sequential':{'answer':new['system_answer'],'seconds_recorded':int(new['latency_ms'])/1000,
                'n_references':int(new['n_references']),**{k:float(new[k]) for k in METRICS},
                'fresh_run':not any(k.startswith(f'{position-1:06d}:') for k in partial),
                'generator_output_metadata':[x for x in observations if x['request']['max_tokens']==8192]},
            'parallel_previous':{'answer':previous['system_answer'],'n_references':int(previous['n_references']),
                'seconds_recorded':int(previous['latency_ms'])/1000,**{k:float(previous[k]) for k in METRICS}}})
    refusal=lambda value:any(x in value.lower() for x in ['không có trong cơ sở tri thức','nằm ngoài phạm vi hiểu biết'])
    result={'count':10,'positions':list(range(4,14)),'model':'gpt-6.2-sol','provider':'ShopAIKey',
        'thinking':'unspecified_default','reranker':False,'workers':1,'api_maximum_inflight':1,
        'same_source_settings_weights_index_packages_verified':True,'per_question':per_question,
        'mean_metrics':{label:{k:statistics.mean(x[label][k] for x in per_question) for k in METRICS}
                        for label in ['sequential','parallel_previous']},
        'refusal_counts':{label:sum(refusal(x[label]['answer']) for x in per_question)
                          for label in ['sequential','parallel_previous']},
        'requests':request_count,
        'provider_usage':{k:sum((x.get('usage') or {}).get(k,0) for x in all_metadata)
                          for k in ['prompt_tokens','completion_tokens','total_tokens']},
        'native_metrics_unchanged':True,'comparison_api_calls':0,'checkpoint_integrity':'ok','unfinished_http_requests':0,
        'limits':'Same questions and technical configuration; newly generated rewrites/contexts, API load and sampling may differ. Parallel per-question latency includes queue waits and overlaps; do not treat sum as batch elapsed. This alone does not isolate causal effect of concurrency.'}
    atomic_json(RUN/'comparison.json',result);atomic_json(RUN/'judge_events.json',events)
    lines=['# GPT6.2 Sol mặc định — 10 câu4–13 chạy tuần tự, không rerank','',
           '| Câu | Giây tuần tự | Cosine tuần tự | Cosine song song cũ | ROUGE-L tuần tự | F1 gốc tuần tự | Nguồn |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for row in per_question:
        s=row['sequential'];p=row['parallel_previous']
        lines.append(f"| {row['position']} | {s['seconds_recorded']:.3f} | {s['cosine']:.4f} | {p['cosine']:.4f} | {s['rouge_l']:.4f} | {s['token_f1']:.4f} | {s['n_references']} |")
    lines += ['',result['limits'],'',
        'Câu4 có startup cooldown khoảng60giây; giữ nguyên thời gian gốc. Câu có fresh_run=false đã resume nên không coi là độ trễ chạy mới. Không sửa prompt/parser, không bật JSON/structured outputs hay ghi đè thinking.',
        '', 'Đáp án/reference/metric/usage/metadata output và mean so sánh cùng10câu nằm trong comparison.json.']
    atomic_bytes(RUN/'SEQUENTIAL10_REPORT.md','\n'.join(lines).encode('utf-8'))
    print(json.dumps({k:v for k,v in result.items() if k!='per_question'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()

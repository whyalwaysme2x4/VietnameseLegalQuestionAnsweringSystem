"""Offline structured/default comparison on identical original positions1-10."""
from pathlib import Path
import csv
import json
import sqlite3
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation_tools.checkpoint_runtime import atomic_json,atomic_bytes,file_hash,digest
from evaluation_tools.gpt62sol_generator_structured10 import RESPONSE_FORMAT
RUN=ROOT/'runs/gpt62sol_generator_structured_first10_20261213'
BASE12=ROOT/'runs/gpt62sol_shopaikey_first2_20261213'
BASE3=ROOT/'runs/gpt62sol_shopaikey_case3_20261213'
BASE4=ROOT/'runs/gpt62sol_default_sequential4_13_20261213'
METRICS=['cosine','rouge_l','token_f1']


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))


def identity(folder):
    with sqlite3.connect((folder/'checkpoints/system_part1.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        return json.loads(db.execute("select value from meta where key='identity'").fetchone()[0])['pipeline']


def main():
    assert json.loads((RUN/'status.json').read_text(encoding='utf-8'))['state']=='completed'
    rows=read_csv(RUN/'predictions.csv')
    baseline=read_csv(BASE12/'predictions.csv')+read_csv(BASE3/'predictions.csv')+read_csv(BASE4/'predictions.csv')[:7]
    assert len(rows)==len(baseline)==10
    current=identity(RUN)
    for folder in [BASE12,BASE3,BASE4]:
        old=identity(folder)
        for field in ['files','settings','model_files','packages','git_index_manifest_sha256']:
            assert current.get(field)==old.get(field),('Unexpected difference beyond structured request policy',field)
    assert all(file_hash(ROOT/path)==sha for path,sha in current['files'].items())
    scope=json.loads((RUN/'scope.json').read_text(encoding='utf-8'))
    generator_calls=[];judges=[]
    with sqlite3.connect((RUN/'checkpoints/system_part1.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
        assert [k for k, in db.execute('select key from samples where completed=1 order by key')]==scope['keys']
        partial=json.loads(db.execute("select value from meta where key='partial_replay_samples'").fetchone()[0])
        for sample,raw in db.execute('select sample,payload from events order by id'):
            value=json.loads(raw)
            if value.get('type') in ['check','grade','regenerate']:judges.append({'position':int(sample.split(':')[0])+1,**value})
    with sqlite3.connect((RUN/'checkpoints/api_dispatch.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
        assert db.execute('select count(*) from network_attempts where ended is null').fetchone()[0]==0
    observations=[]
    for path in (RUN/'observations').rglob('call_*.json'):
        value=json.loads(path.read_text(encoding='utf-8'))
        assert not value.get('thinking_override_present') and not value.get('reasoning_effort_override_present')
        observations.append(value)
        if value['request']['max_tokens']==8192 and value.get('http_status')==200:
            generator_calls.append((value['sample_key'],value['ordinal']))
    receipts=[json.loads(path.read_text(encoding='utf-8')) for path in (RUN/'structured_receipts').glob('*.json')]
    valid={(r['sample_key'],r['ordinal']) for r in receipts if r.get('schema_valid')}
    assert set(generator_calls)<=valid
    assert all(r['schema_sha256']==digest(RESPONSE_FORMAT) and r['only_added_request_field']=='response_format' for r in receipts)
    compared=[]
    for position,new,old in zip(range(1,11),rows,baseline):
        assert all(new[k]==old[k] for k in ['question','answer','domain'])
        item={'position':position,'question':new['question'],'reference_answer':new['answer']}
        for label,row in [('structured',new),('default_no_schema',old)]:
            item[label]={'answer':row['system_answer'],'sources':int(row['n_references']),
                'seconds_recorded':int(row['latency_ms'])/1000,**{k:float(row[k]) for k in METRICS}}
        item['structured']['latency_fresh']=not any(k.startswith(f'{position-1:06d}:') for k in partial)
        compared.append(item)
    refusal=lambda text:any(s in text.lower() for s in ['không có trong cơ sở tri thức','nằm ngoài phạm vi hiểu biết'])
    result={'positions':list(range(1,11)),'n':10,'model':'gpt-6.2-sol','provider':'ShopAIKey',
        'reasoning':'unspecified_default','reranker':False,'workers':1,
        'request_change':'Generator only: response_format=json_schema strict=true, required answer:string and key:integer[]',
        'source_prompts_parser_pipeline_metrics_weights_index_settings_match_baseline':True,
        'metrics':{label:{k:statistics.mean(item[label][k] for item in compared) for k in METRICS}
                   for label in ['structured','default_no_schema']},
        'refusal_counts':{label:sum(refusal(item[label]['answer']) for item in compared) for label in ['structured','default_no_schema']},
        'native_per_question_results':compared,'generator_requests_with_validated_schema':len(valid),
        'requests_observed':len(observations),
        'provider_usage':{k:sum((r.get('usage') or {}).get(k,0) for r in observations) for k in ['prompt_tokens','completion_tokens','total_tokens']},
        'structured_native_latency_sum_seconds':sum(item['structured']['seconds_recorded'] for item in compared),
        'judge_events':judges,'checkpoint_integrity':'ok','unfinished_http':0,'comparison_api_calls':0,
        'limits':'Pilot10, same original questions but generated rewrites/contexts and provider load can differ. Baseline assembled from multiple runs has multiple startup cooldowns; do not compare unadjusted summed time as causal speed effect. Schema adherence does not establish legal correctness or prove provider internal constrained decoding.'}
    atomic_json(RUN/'comparison.json',result)
    lines=['# Structured Outputs riêng Generator — 10 câu đầu, tuần tự, không rerank','',
           '| Câu | Giây | Cosine schema | Cosine không schema | ROUGE-L schema | Token-F1 gốc schema | Nguồn |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for item in compared:
        new,old=item['structured'],item['default_no_schema']
        lines.append(f"| {item['position']} | {new['seconds_recorded']:.3f} | {new['cosine']:.4f} | {old['cosine']:.4f} | {new['rouge_l']:.4f} | {new['token_f1']:.4f} | {new['sources']} |")
    o=result['metrics']['structured'];lines += [f"| Trung bình điểm | | {o['cosine']:.4f} | | {o['rouge_l']:.4f} | {o['token_f1']:.4f} | |",'',
        'Chỉ thêm response_format=json_schema strict=true ở request Generator. Giữ nguyên prompt/parser/các agent khác và metric gốc. key=[] vẫn được phép khi thực sự không có nguồn; không tự tạo citations.',
        '',result['limits'],'', 'Câu1 có cooldown khởi động; nếu có resume thì thời gian native không phải fresh full pipeline. Xem comparison.json cho đáp án, reference, thời gian và cảnh báo Checker.']
    atomic_bytes(RUN/'STRUCTURED_FIRST10_REPORT.md','\n'.join(lines).encode('utf-8'))
    print(json.dumps({k:v for k,v in result.items() if k not in ['native_per_question_results','judge_events']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()

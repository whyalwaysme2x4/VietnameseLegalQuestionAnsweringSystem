"""Offline comparison of completed low/default GPT6.2Sol on same first3 rows."""
from pathlib import Path
import csv
import json
import sqlite3
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation_tools.checkpoint_runtime import atomic_json,atomic_bytes,file_hash
RUN=ROOT/'runs/gpt62sol_low_first3_20261213'
DEFAULT12=ROOT/'runs/gpt62sol_shopaikey_first2_20261213'
DEFAULT3=ROOT/'runs/gpt62sol_shopaikey_case3_20261213'
METRICS=['cosine','rouge_l','token_f1']


def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))


def checkpoint(run):
    with sqlite3.connect((run/'checkpoints/system_part1.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
        identity=json.loads(db.execute("select value from meta where key='identity'").fetchone()[0])['pipeline']
        partial=json.loads(db.execute("select value from meta where key='partial_replay_samples'").fetchone()[0])
        judges=[]
        for sample,raw in db.execute('select sample,payload from events order by id'):
            event=json.loads(raw)
            if event.get('type') in ('check','regenerate','grade'):
                judges.append({'position':int(sample.split(':')[0])+1,**event})
        complete=[key for key, in db.execute('select key from samples where completed=1 order by key')]
    return identity,partial,judges,complete


def timing_and_usage(run,position):
    # Native wall includes pacing/cooldown. Record these waits separately so
    # baseline case3's own process startup is not mistaken for a thinking cost.
    with sqlite3.connect((run/'checkpoints/api_dispatch.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
        assert db.execute('select count(*) from network_attempts where ended is null').fetchone()[0]==0
        network={ordinal:ended-start for ordinal,start,ended in db.execute(
            'select ordinal,dispatched,ended from network_attempts where sample like ? and http_status=200 order by id',
            (f'{position-1:06d}:%',))}
    observations={}
    for path in sorted((run/'observations'/f'question_{position}').rglob('call_*.json')):
        item=json.loads(path.read_text(encoding='utf-8'))
        if item.get('http_status')==200:observations[item['ordinal']]=item
    assert set(observations)==set(network)
    reasoning=[((item.get('usage') or {}).get('completion_tokens_details') or {}).get('reasoning_tokens')
               for item in observations.values()]
    return {'requests':len(network),'sum_http_seconds':sum(network.values()),
            'gate_and_dispatch_overhead_seconds':sum(max(0,item['http_seconds']-network[n]) for n,item in observations.items()),
            'provider_usage':{k:sum((item.get('usage') or {}).get(k,0) for item in observations.values())
                              for k in ['prompt_tokens','completion_tokens','total_tokens']},
            'reported_reasoning_tokens_sum':sum(n for n in reasoning if n is not None),
            'requests_missing_reasoning_token_details':sum(n is None for n in reasoning),
            'response_issues':[{'ordinal':n,'finish_reason':item.get('finish_reason'),'content_shape':item.get('content')}
                               for n,item in observations.items()
                               if item.get('finish_reason')!='stop' or not (item.get('content') or {}).get('characters')],
            'metadata_effort_override_flags':[item.get('reasoning_effort_override_present',False) for item in observations.values()]}


def main():
    assert json.loads((RUN/'status.json').read_text(encoding='utf-8'))['state']=='completed'
    new=csv_rows(RUN/'predictions.csv')
    old=csv_rows(DEFAULT12/'predictions.csv')+csv_rows(DEFAULT3/'predictions.csv')
    assert len(new)==len(old)==3
    identity,partial,judges,complete=checkpoint(RUN)
    scope=json.loads((RUN/'scope.json').read_text(encoding='utf-8'))
    assert complete==scope['keys']
    assert all(file_hash(ROOT/name)==sha for name,sha in identity['files'].items())
    for baseline in [DEFAULT12,DEFAULT3]:
        previous=checkpoint(baseline)[0]
        for field in ['files','model_files','packages','settings','git_index_manifest_sha256']:
            assert identity.get(field)==previous.get(field),('Unexpected baseline difference',field)
    comparisons=[]
    for i,(a,b) in enumerate(zip(new,old),1):
        assert all(a[k]==b[k] for k in ['domain','question','answer'])
        row={'position':i,'question':a['question'],'reference_answer':a['answer']}
        for label,item,folder in [('low',a,RUN),('default',b,DEFAULT12 if i<3 else DEFAULT3)]:
            _,resume,_,_=checkpoint(folder)
            info=timing_and_usage(folder,i)
            row[label]={'answer':item['system_answer'],'n_references':int(item['n_references']),
                        **{m:float(item[m]) for m in METRICS},'seconds_recorded':int(item['latency_ms'])/1000,
                        'latency_fresh':not any(k.startswith(f'{i-1:06d}:') for k in resume),**info}
            row[label]['seconds_excluding_gate_wait']=row[label]['seconds_recorded']-info['gate_and_dispatch_overhead_seconds']
            if label=='low':
                assert all(info['metadata_effort_override_flags'])
                with sqlite3.connect((RUN/'checkpoints/system_part1.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
                    ordinals=[n for n, in db.execute('select ordinal from calls where sample=? and active=1 order by ordinal',(scope['keys'][i-1],))]
                for ordinal in ordinals:
                    receipt=json.loads((RUN/'reasoning_policy_receipts'/f'{i-1:06d}_call{ordinal:02d}.json').read_text(encoding='utf-8'))
                    assert receipt['reasoning_effort']=='low' and receipt['only_added_field']=='reasoning_effort'
                    assert receipt['original_prompt_and_sampling_and_budgets_preserved']
        row['delta_low_minus_default']={m:row['low'][m]-row['default'][m] for m in METRICS}
        row['seconds_difference_excluding_gate']=row['low']['seconds_excluding_gate_wait']-row['default']['seconds_excluding_gate_wait']
        comparisons.append(row)
    result={'positions':[1,2,3],'model':'gpt-6.2-sol','provider':'ShopAIKey','reranker':False,
        'changed_request_field_only':{'reasoning_effort':'low'},'scope':'all LLM agents',
        'same_source_modelweights_packages_index_settings_verified':True,
        'comparisons':comparisons,
        'means':{label:{**{m:statistics.mean(r[label][m] for r in comparisons) for m in METRICS},
                       'seconds_recorded':statistics.mean(r[label]['seconds_recorded'] for r in comparisons),
                       'seconds_excluding_gate_wait':statistics.mean(r[label]['seconds_excluding_gate_wait'] for r in comparisons)}
                 for label in ['default','low']},
        'judge_events':judges,'checkpoint_integrity':'ok','unfinished_http_requests':0,
        'comparison_api_calls':0,'native_metrics_unchanged':True,
        'limits':'3-question pilot; default reasoning level is unspecified, not confirmed high. Provider may ignore effort; request acceptance alone does not prove its internal reasoning setting. Time varies with API load and altered iteration/regeneration outcomes. Gate-adjusted values are derived, native latency remains intact.'}
    atomic_json(RUN/'comparison.json',result)
    lines=['# GPT6.2 Sol: reasoning low so với mặc định — 3 câu gốc, không rerank','',
           '| Câu | Giây gốc mặc định | Giây gốc low | Cosine mặc định | Cosine low | ROUGE-L low | Token-F1 gốc low |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for r in comparisons:
        a,b=r['default'],r['low']
        lines.append(f"| {r['position']} | {a['seconds_recorded']:.3f} | {b['seconds_recorded']:.3f} | {a['cosine']:.4f} | {b['cosine']:.4f} | {b['rouge_l']:.4f} | {b['token_f1']:.4f} |")
    lines += ['', '| Chế độ | Cosine TB | ROUGE-L TB | Token-F1 gốc TB | Giây/câu sau loại chờ gate |',
              '|---|---:|---:|---:|---:|']
    for label in ['default','low']:
        m=result['means'][label]
        lines.append(f"| {label} | {m['cosine']:.4f} | {m['rouge_l']:.4f} | {m['token_f1']:.4f} | {m['seconds_excluding_gate_wait']:.3f} |")
    lines += ['', 'Mặc định không gửi reasoning_effort; không khẳng định là high. Low gửi đúng trường reasoning_effort=low tới mọi request, các trường khác giữ nguyên.',
              '', 'Baseline câu1 và câu3 thuộc hai lần khởi động nên đều có cooldown; run low chỉ có cooldown đầu câu1. comparison.json xuất thời gian gốc lẫn thời gian suy ra sau loại chờ dispatcher để tránh so sánh lệch.',
              '', result['limits'], '', 'Đáp án/reference/nguồn, usage, token suy luận được provider báo, cảnh báo Checker và chênh lệch metric từng câu nằm trong comparison.json. Không có lời gọi API khi so sánh.']
    atomic_bytes(RUN/'COMPARISON_LOW_VS_DEFAULT_3.md','\n'.join(lines).encode('utf-8'))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

"""Compare native completed System scores on identical two questions; no API."""
from pathlib import Path
import csv
import json
import sqlite3
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation_tools.checkpoint_runtime import atomic_json,atomic_bytes,file_hash
RUN=ROOT/'runs/gpt62sol_shopaikey_first2_20261213'
BASE=ROOT/'runs/gpt6sol_shopaikey_original5_20261213'
MORNING=ROOT/'runs/original20_rerank_ab/nghimmo_gpt6sol_20261213'


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def main():
    status=json.loads((RUN/'status.json').read_text(encoding='utf-8'))
    assert status['state']=='completed' and status['completed']==2
    rows=read_csv(RUN/'predictions.csv');old=read_csv(BASE/'stopped3/predictions.csv')[:2]
    morning=read_csv(MORNING/'stopped8/without_rerank_scored.csv')[:2]
    assert len(rows)==len(old)==len(morning)==2
    with sqlite3.connect((RUN/'checkpoints/system_part1.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
        assert db.execute('select count(*) from samples where completed=1').fetchone()[0]==2
        ident=json.loads(db.execute("select value from meta where key='identity'").fetchone()[0])['pipeline']
        partial=json.loads(db.execute("select value from meta where key='partial_replay_samples'").fetchone()[0])
        assert all(file_hash(ROOT/name)==sha for name,sha in ident['files'].items())
    with sqlite3.connect((BASE/'checkpoints/system_part1.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        oldident=json.loads(db.execute("select value from meta where key='identity'").fetchone()[0])['pipeline']
        oldpartial=json.loads(db.execute("select value from meta where key='partial_replay_samples'").fetchone()[0])
    for k in ['files','model_files','packages','git_index_manifest_sha256']:
        assert ident.get(k)==oldident.get(k),('Unexpected change versus GPT6Sol baseline',k)
    changed={k:[oldident['settings'].get(k),ident['settings'].get(k)] for k in set(ident['settings'])|set(oldident['settings'])
             if ident['settings'].get(k)!=oldident['settings'].get(k)}
    assert set(changed)=={'OPENAI_MODEL'},changed
    with sqlite3.connect((RUN/'checkpoints/api_dispatch.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
        assert db.execute('select count(*) from network_attempts where ended is null').fetchone()[0]==0
    metrics=['cosine','rouge_l','token_f1'];comp=[]
    for i,(new,previous,early) in enumerate(zip(rows,old,morning),1):
        assert all(new[k]==previous[k]==early[k] for k in ['question','answer','domain'])
        item={'position':i,'question':new['question'],'reference_answer':new['answer']}
        for label,row,part in [('gpt62sol',new,partial),('gpt6sol_same_provider',previous,oldpartial),('gpt6sol_morning_nghimmo',early,None)]:
            item[label]={'answer':row['system_answer'],'n_references':int(row['n_references']),
                         'seconds_recorded':int(row['latency_ms'])/1000,
                         'latency_fresh':None if part is None else not any(k.startswith(f'{i-1:06d}:') for k in part),
                         **{m:float(row[m]) for m in metrics}}
        item['delta_vs_same_provider']={m:float(new[m])-float(previous[m]) for m in metrics}
        comp.append(item)
    usage=[]
    for i in [1,2]:
        calls=[]
        for f in (RUN/'observations'/f'question_{i}').rglob('call_*.json'):
            value=json.loads(f.read_text(encoding='utf-8'))
            if value.get('usage'):calls.append(value)
        usage.append({'position':i,'requests_with_usage':len(calls),
                      **{k:sum(x['usage'].get(k,0) for x in calls) for k in ['prompt_tokens','completion_tokens','total_tokens']}})
    result={'n':2,'scope':'original System dataset positions1,2; reranker disabled',
            'main_baseline':'Completed GPT6Sol same-provider first2; not provisional Generator-only rerun',
            'identity_verified':'same pipeline/source/model weights/packages/index; only configured LLM model differs',
            'changed_settings':changed,'questions':comp,'provider_usage':usage,
            'mean_metrics':{label:{m:statistics.mean(x[label][m] for x in comp) for m in metrics}
                            for label in ['gpt62sol','gpt6sol_same_provider','gpt6sol_morning_nghimmo']},
            'limitations':'2-question pilot; API sampling variance remains. Baseline q1 continuation latency is not comparable to a fresh run. Morning baseline has a different provider.',
            'api_calls_for_comparison':0,'checkpoint_integrity':'ok','unfinished_http':0}
    atomic_json(RUN/'comparison.json',result)
    lines=['# GPT6.2 Sol so với GPT6 Sol — cùng hai câu đầu, không rerank','',
           '| Câu | GPT6.2 giây | Cosine6.2 | ROUGE-L6.2 | F1gốc6.2 | Cosine6 cùngprovider |',
           '|---|---:|---:|---:|---:|---:|']
    for c in comp:
        x=c['gpt62sol'];oldscore=c['gpt6sol_same_provider']['cosine']
        lines.append(f"| {c['position']} | {x['seconds_recorded']:.3f} | {x['cosine']:.4f} | {x['rouge_l']:.4f} | {x['token_f1']:.4f} | {oldscore:.4f} |")
    lines += ['',result['limitations'],'',
              'Câu1 có startup cooldown khoảng60giây; thời gian không gồm nạp model và chấm metric offline. Nếu latency_fresh=false, đó là thời gian lần tiếp tục có replay, không dùng để so tốc độ.',
              '', 'Đáp án, reference, số nguồn, usage và đối chiếu buổi sáng nằm trong comparison.json. Điểm đều do hàm metric gốc tính.']
    atomic_bytes(RUN/'COMPARISON_FIRST2.md','\n'.join(lines).encode('utf-8'))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

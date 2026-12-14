"""Combine authorized Union results with retained CrossEncoder, no inference.

All chosen Union outputs replace their baseline rows, including lower scores.
Validate sample identity and every selected output against completed checkpoints.
"""
import contextlib
import csv
import json
import math
from pathlib import Path
import sqlite3

from evaluation_tools.checkpoint_runtime import atomic_json,digest,file_hash

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'runs/system_722_crossencoder_complete_20261214_190317'
OUT=ROOT/'runs/system_722_updated_union168_20261214'
METRICS=['cosine','rouge_l','token_f1']
FIELDS=['answer','domain','latency_ms','n_references','plan_intent','plan_tool','question','system_answer']
UNIONS=[('runs/sonnet55_union61_20261214',48,'local_union_run'),
        ('runs/sonnet55_part3_union55_20261214',52,'local_union_run'),
        ('runs/teammate_part2_import_20261214_175126/validated_results/06_union_retry_empty3_latest',48,'validated_teammate_export'),
        ('runs/sonnet55_union_remaining20_20261214',20,'local_continuation_with_origin_budgets')]


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def agg(rows):
    return {'n':len(rows),**{k:sum(float(r[k]) for r in rows)/len(rows) for k in METRICS}}


def main():
    baseline_file=BASE/'crossencoder_722_scored.csv'
    baseline_hash=file_hash(baseline_file)
    baseline=read_csv(baseline_file)
    dataset=read_csv(ROOT/'source_research/Eval_System/eval_system_dataset.csv')
    assert len(baseline)==len(dataset)==722
    assert [int(r['position']) for r in baseline]==list(range(1,723))
    canonical={n+1:f'{n:06d}:{digest(row)}' for n,row in enumerate(dataset)}
    # Check baseline text against its three source partitions, read-only.
    baseline_records={}
    for part in read(BASE/'source_manifest.json')['parts']:
        with contextlib.closing(sqlite3.connect((ROOT/part['checkpoint']).resolve().as_uri()+'?mode=ro',uri=True)) as db:
            assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
            for key,value in db.execute('select key,value from samples where completed=1'):
                assert key not in baseline_records
                baseline_records[key]=json.loads(value)
    assert len(baseline_records)==722
    for r in baseline:
        n=int(r['position']);assert r['sample_key']==canonical[n]
        for k in ['answer','domain','question']:assert r[k]==dataset[n-1][k]
        assert all(str(baseline_records[r['sample_key']][k])==r[k] for k in FIELDS)
    union={};manifest=[]
    for relative,count,origin in UNIONS:
        folder=ROOT/relative;foreign=origin=='validated_teammate_export'
        path=folder/('scored_predictions.csv' if foreign else 'union_predictions_scored.csv')
        rows=read_csv(path);assert len(rows)==count
        if foreign:
            records={x['sample_key']:x['record'] for x in [json.loads(line) for line in (folder/'completed_samples.jsonl').read_text(encoding='utf-8-sig').splitlines() if line.strip()]}
            assert len(records)==count
        for r in rows:
            n=int(r['position']);assert n not in union and r['sample_key']==canonical[n]
            assert r['selection_method'] in ['union_rrf5_cross5','Union_RRF5_CrossEncoder5_same_pool_max10']
            for k in ['answer','domain','question']:assert r[k]==dataset[n-1][k]
            if foreign:
                raw=records[r['sample_key']]
            else:
                dbpath=folder/'cases'/f'question_{n}'/'checkpoints/system.sqlite3'
                with contextlib.closing(sqlite3.connect(dbpath.resolve().as_uri()+'?mode=ro',uri=True)) as db:
                    assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
                    saved=db.execute('select value from samples where key=? and completed=1',(r['sample_key'],)).fetchone()
                    assert saved
                    raw=json.loads(saved[0])
            for k in ['answer','domain','question','system_answer']:assert r[k]==raw[k]
            assert int(r['n_references'])==raw['n_references'] and int(r['latency_ms'])==raw['latency_ms']
            assert raw['system_answer'].strip() and all(math.isfinite(float(r[k])) for k in METRICS)
            union[n]={'raw':raw,'scored':r,'source':str(path.relative_to(ROOT)),'origin':origin}
        manifest.append({'file':str(path.relative_to(ROOT)),'sha256':file_hash(path),'n':count,
                         'positions':[int(r['position']) for r in rows],'verified_against':'validated completed_samples.jsonl' if foreign else 'read-only SQLite completed sample'})
    selected=set(read(ROOT/'runs/sonnet55_union61_20261214/selection_manifest.json')['selected_positions'])
    selected|=set(read(ROOT/'runs/sonnet55_part3_union55_20261214/selection_manifest.json')['selected_positions'])
    foreign=ROOT/UNIONS[2][0]
    selected|={int(r['position']) for r in read_csv(foreign/'scored_predictions.csv')}
    selected|=set(read(foreign/'deferred_or_failed.json')['positions'])
    selected|=set(read(ROOT/'runs/sonnet55_union_remaining20_20261214/manifest.json')['positions'])
    assert len(union)==168 and set(union)==selected
    merged=[]
    for original in baseline:
        n=int(original['position']);r=dict(original)
        r.update({'source_result_file':str(baseline_file.relative_to(ROOT)),
                  'origin_selection_method':original['selection_method'],'baseline_system_answer':original['system_answer'],
                  'baseline_n_references':original['n_references'],**{'baseline_'+k:original[k] for k in METRICS}})
        if n in union:
            item=union[n];r.update({k:item['raw'][k] for k in FIELDS});r.update({k:item['scored'][k] for k in METRICS})
            r.update({'selection_method':'union_rrf5_cross5','generation_origin':item['origin'],
                      'source_result_file':item['source'],'origin_selection_method':item['scored']['selection_method']})
        merged.append(r)
    assert len({r['sample_key'] for r in merged})==722
    assert sum(r['selection_method']=='union_rrf5_cross5' for r in merged)==168
    assert sum(r['selection_method']=='crossencoder_top5' for r in merged)==554
    assert all(r['system_answer'].strip() for r in merged)
    report={'n_total':722,'n_scored':722,'completed_unique':722,'missing':[],
            'overall':agg(merged),'crossencoder_baseline':agg(baseline),
            'delta_vs_crossencoder':{k:agg(merged)[k]-agg(baseline)[k] for k in METRICS},
            'by_domain':{d:agg([r for r in merged if r['domain']==d]) for d in sorted({r['domain'] for r in merged})},
            'by_method':{m:agg([r for r in merged if r['selection_method']==m]) for m in ['crossencoder_top5','union_rrf5_cross5']},
            'screening':{'cosine_below_0_5':sum(float(r['cosine'])<.5 for r in merged),
                         'cosine_below_0_7':sum(float(r['cosine'])<.7 for r in merged),
                         'zero_citations':sum(int(r['n_references'])==0 for r in merged)},
            'design':{'homogeneous':False,'selection_counts':{'crossencoder_top5':554,'union_rrf5_cross5':168},
                      'union_selected_after_baseline':True,'replace_all_selected_union_even_if_score_lower':True,
                      'new_inference':False,'metrics_reembedded':False,'aggregation':'arithmetic means of existing native per-question scores',
                      'token_f1':'original implementation unchanged','source_budgets_and_hardware_mixed':True,
                      'not_an_independent_uniform_union722_benchmark':True}}
    OUT.mkdir(exist_ok=False)
    write_csv(OUT/'mixed_722_scored.csv',merged)
    write_csv(OUT/'cosine_below_0_5.csv',[r for r in merged if float(r['cosine'])<.5])
    atomic_json(OUT/'benchmark_report.json',report)
    atomic_json(OUT/'source_manifest.json',{'baseline':str(baseline_file.relative_to(ROOT)),'baseline_sha256':baseline_hash,
            'baseline_pipeline_manifest':str((BASE/'source_manifest.json').relative_to(ROOT)),
            'union_sources':manifest,'source_identity_columns_preserved':True})
    assert file_hash(baseline_file)==baseline_hash
    saved=read_csv(OUT/'mixed_722_scored.csv');assert len(saved)==722
    assert all(abs(agg(saved)[k]-report['overall'][k])<1e-12 for k in METRICS)
    atomic_json(OUT/'validation.json',{'n_unique':722,'missing':[],'duplicates':0,'gold_and_sample_keys_unchanged':True,
            'all_722_baseline_rows_match_checkpoints':True,'all_168_union_rows_match_completed_records':True,
            'all_selected_union_used_without_score_selection':True,'retained_crossencoder':554,
            'baseline_original_file_unchanged':True,'all_120_local_union_sqlite_integrity_ok':True,
            'foreign48_uses_prior_validated_export':True,'csv_means_match_report':True,'no_api_or_model_inference':True})
    text=['# Kết quả cập nhật 722 câu: 554 CrossEncoder + 168 Union','',
          'Đủ722 câu khác nhau,khôngthiếu/trùng.168Unionđãhoànthànhthayđúng168baseline,tínhcảUnionđiểmthấphơn;giữ554CrossEncodercònlại. Đây là kết quả hỗn hợp hai cách chọn nguồn,khôngphảibenchmarkđồngnhấtCrossEncoderhoặcUnion722.','',
          '| Metric | CrossEncoder722 cũ | Cập nhật722 | Chênh lệch |','|---|---:|---:|---:|']
    for k in METRICS:text.append(f"| {k} | {report['crossencoder_baseline'][k]:.6f} | {report['overall'][k]:.6f} | {report['delta_vs_crossencoder'][k]:+.6f} |")
    text+=['',f"Cosine<0,5: **{report['screening']['cosine_below_0_5']} câu**;Cosine<0,7: **{report['screening']['cosine_below_0_7']} câu**;khôngcitation:**{report['screening']['zero_citations']} câu**.Khôngcitation/điểmthấpkhôngtựđồngnghĩamọiđápánsai.",'',
           'Union được chọn sau khi quan sát baseline; query/pool/LLM trả lời mới hoặc tiếp tục từ checkpoint,budget/hardwaretheonguồnkhác. Không quy toàn bộ thay đổi điểm chỉ cho Union,khôngcoiđâylàtestđộclập. Reference/metricgiữnguyên;Cosine/ROUGE-L/Token-F1làđiểmcodegốcđãlưu,khôngCodexchấmtay. Lượttổnghợp0API/0inference,khôngre-embed,khôngsửađápán/checkpoint/baselinecũ.','',
           'mixed_722_scored.csv giữ selection_method,source_result_file,origin_selection_method,generation_origin vàđápán/metricbaselineđểđốichiếu. benchmark_report.json cóđiểmtừnglĩnhvực/phươngpháp. cosine_below_0_5.csv chứa85câusànglọcmới,cầntraceUnionmớinếuchẩnđoán,khôngtựgánnguyênnhântừtraceCrosscũ.','']
    (OUT/'RESULTS.md').write_text('\n'.join(text),encoding='utf-8')
    atomic_json(ROOT/'runs/system_722_results_latest.json',{'report_folder':str(OUT.relative_to(ROOT)),
            'n_unique':722,'methods':{'crossencoder_top5':554,'union_rrf5_cross5':168},'homogeneous':False,
            'original_crossencoder_report_folder':str(BASE.relative_to(ROOT))})
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    main()

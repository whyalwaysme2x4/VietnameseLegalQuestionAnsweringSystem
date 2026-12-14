"""Latest722: keep every authorized Union output, apply one versioned gold fix.

No new generation/inference; separate changes of outputs from reference repair.
"""
import contextlib
import copy
import csv
import json
from pathlib import Path
import sqlite3

from evaluation_tools.checkpoint_runtime import atomic_json,digest,file_hash

ROOT=Path(__file__).resolve().parents[1]
PREVIOUS=ROOT/'runs/system_722_updated_union168_20261214'
NEW=ROOT/'runs/sonnet55_union_new13_20261214'
REV=ROOT/'source_research/Eval_System/dataset_revisions/goldfix696_v1'
OUT=ROOT/'runs/system_722_union178_goldfix696_20261214'
METRICS=['cosine','rouge_l','token_f1']
FIELDS=['answer','domain','latency_ms','n_references','plan_intent','plan_tool','question','system_answer']


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def agg(rows):return {'n':len(rows),**{k:sum(float(r[k]) for r in rows)/len(rows) for k in METRICS}}


def main():
    old_file=PREVIOUS/'mixed_722_scored.csv';old_hash=file_hash(old_file)
    rows=csv_rows(old_file);before=copy.deepcopy(rows)
    assert len(rows)==len({r['sample_key'] for r in rows})==722
    assert read(PREVIOUS/'validation.json')['all_168_union_rows_match_completed_records']
    additions=csv_rows(NEW/'union_predictions_scored.csv')
    assert len(additions)==10 and read(NEW/'validation.json')['all_completed_rows_match_checkpoints']
    assert read(NEW/'status.json')['deferred_positions']==[520,610,634]
    for addition in additions:
        n=int(addition['position']);row=rows[n-1]
        assert int(row['position'])==n and row['selection_method']=='crossencoder_top5'
        assert all(row[k]==addition[k] for k in ['sample_key','question','domain','answer'])
        path=NEW/'cases'/f'question_{n}'/'checkpoints/system.sqlite3'
        with contextlib.closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
            assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
            result=db.execute('select value from samples where key=? and completed=1',(addition['sample_key'],)).fetchone()
            assert result
            raw=json.loads(result[0]);assert all(str(raw[k])==addition[k] for k in FIELDS)
        row.update({k:addition[k] for k in FIELDS+METRICS})
        row.update(selection_method='union_rrf5_cross5',generation_origin='local_union_new13',
                   source_result_file=str((NEW/'union_predictions_scored.csv').relative_to(ROOT)),
                   origin_selection_method=addition['selection_method'])
    original_gold=copy.deepcopy(rows)
    assert sum(r['selection_method']=='union_rrf5_cross5' for r in rows)==178
    manifest=read(REV/'manifest.json');dataset=ROOT/manifest['revised_dataset']
    assert file_hash(dataset)==manifest['revised_sha256']
    revised=csv_rows(dataset);assert len(revised)==722
    correction=read(NEW/'goldfix696_scoring/comparison.json')
    assert correction['revision_dataset_sha256']==file_hash(dataset)
    assert correction['revision_manifest_sha256']==file_hash(REV/'manifest.json')
    assert correction['system_answer_sha256']==digest(rows[695]['system_answer'])
    corrected_scores=csv_rows(NEW/'goldfix696_scoring/corrected_reference_scored.csv')
    assert len(corrected_scores)==1 and corrected_scores[0]['question']==rows[695]['question']
    assert corrected_scores[0]['system_answer']==rows[695]['system_answer']
    assert corrected_scores[0]['answer']==revised[695]['answer']
    for i,row in enumerate(rows):
        row['generation_sample_key']=row['sample_key']
        row['evaluation_sample_key']=row['sample_key']
        row['reference_version']='goldfix696_v1'
        row['generation_dataset_sha256']=manifest['original_sha256']
        row['evaluation_dataset_sha256']=manifest['revised_sha256']
        row['metric_source_file']=row['source_result_file']
        row['reference_changed']=i==695
        row['original_reference_answer']=row['answer']
        row['baseline_metric_reference_version']='original_dataset'
        assert row['domain']==revised[i]['domain'] and row['question']==revised[i]['question']
        if i==695:
            assert row['sample_key']==manifest['old_sample_key']
            row['answer']=revised[i]['answer']
            row['sample_key']=row['evaluation_sample_key']=manifest['new_sample_key']
            row.update({k:corrected_scores[0][k] for k in METRICS})
            row['metric_source_file']=str((NEW/'goldfix696_scoring/corrected_reference_scored.csv').relative_to(ROOT))
        assert row['answer']==revised[i]['answer']
        assert row['sample_key']==f'{i:06d}:{digest(revised[i])}'
    assert len({r['generation_sample_key'] for r in rows})==len({r['sample_key'] for r in rows})==722
    assert all(rows[n-1]['selection_method']=='crossencoder_top5' and rows[n-1]['system_answer'].strip() for n in [520,610,634])
    metrics_before=agg(before);metrics_after_union=agg(original_gold);metrics_current=agg(rows)
    report={'n_total':722,'n_scored':722,'completed_unique':722,'missing':[],
        'overall':metrics_current,'reference_version':'goldfix696_v1',
        'methods':{'crossencoder_top5':544,'union_rrf5_cross5':178},
        'union_attempts_pending':[520,610,634],'pending_union_uses_completed_crossencoder':True,
        'by_domain':{d:agg([r for r in rows if r['domain']==d]) for d in sorted({r['domain'] for r in rows})},
        'by_part':{p:agg([r for r in rows if int(r['part'])==p]) for p in [1,2,3]},
        'comparisons':{'previous_union168_original_gold':metrics_before,
            'union178_original_gold':metrics_after_union,'union178_goldfix696':metrics_current,
            'effect_of_10_new_outputs':{k:metrics_after_union[k]-metrics_before[k] for k in METRICS},
            'effect_of_reference696_correction':{k:metrics_current[k]-metrics_after_union[k] for k in METRICS}},
        'screening':{'cosine_below_0_5':sum(float(r['cosine'])<.5 for r in rows),
            'cosine_below_0_7':sum(float(r['cosine'])<.7 for r in rows),
            'zero_citations':sum(int(r['n_references'])==0 for r in rows)},
        'design':{'homogeneous':False,'union_posthoc_selected':True,'gold_repair_posthoc':True,
            'all_selected_completed_union_used_even_if_score_lower':True,'token_f1_original':True,
            'new_generation_or_inference_during_aggregation':False,'not_uniform_union722_benchmark':True,
            'different_source_budgets_and_hardware':True,'reference_change_not_model_improvement':True}}
    OUT.mkdir(exist_ok=False)
    write_csv(OUT/'mixed_722_goldfix696_scored.csv',rows)
    write_csv(OUT/'mixed_722_original_gold_scored.csv',original_gold)
    write_csv(OUT/'cosine_below_0_5.csv',[r for r in rows if float(r['cosine'])<.5])
    atomic_json(OUT/'benchmark_report.json',report)
    sources=[old_file,NEW/'union_predictions_scored.csv',NEW/'validation.json',dataset,REV/'manifest.json',
             NEW/'goldfix696_scoring/corrected_reference_scored.csv',NEW/'goldfix696_scoring/comparison.json']
    atomic_json(OUT/'source_manifest.json',{'sources':[{'path':str(p.relative_to(ROOT)),'sha256':file_hash(p)} for p in sources],
        'old_full_lineage_manifest':str((PREVIOUS/'source_manifest.json').relative_to(ROOT)),
        'generation_and_evaluation_keys_separated_for_696':True})
    assert file_hash(old_file)==old_hash
    saved=csv_rows(OUT/'mixed_722_goldfix696_scored.csv')
    assert len(saved)==722 and all(abs(agg(saved)[k]-metrics_current[k])<1e-12 for k in METRICS)
    validation={'unique722':True,'no_missing_or_duplicate_questions':True,'all_revised_gold_rows_and_keys_match':True,
        'new10_answers_match_checkpoints':True,'previous168_union_validation_retained':True,
        'only_reference696_changed':True,'corrected696_metrics_match_frozen_offline_score':True,
        'prior_artifacts_unchanged':True,'union178_cross544':True,'pending_union_uses_cross':[520,610,634],
        'no_new_api_or_model_inference':True,'csv_means_match_report':True}
    atomic_json(OUT/'validation.json',validation)
    text=['# Tổng hợp 722 câu hiện tại — goldfix696_v1','',
          'Đủ722 câu khác nhau:544CrossEncoder+178Union. Ba câu520,610,634chưa hoàn tấtUnion nên vẫn dùngCrossEncodercompleted;không phải ba câu thiếu kết quả của tập722. GiữcảUnionđiểmthấphơn,khôngchọnmaxscore.','',
          '| Metric | Bảng trước (168Union, gold gốc) | Thêm10Union, gold gốc | Hiện tại, sửa gold696 |','|---|---:|---:|---:|']
    for k in METRICS:text.append(f'| {k} | {metrics_before[k]:.6f} | {metrics_after_union[k]:.6f} | {metrics_current[k]:.6f} |')
    text+=['',f"Cosine<0,5: **{report['screening']['cosine_below_0_5']} câu**. Cosine<0,7: **{report['screening']['cosine_below_0_7']} câu**. Khôngcitation: **{report['screening']['zero_citations']} câu**.",'',
           'Đây là mixed methods,Unionchọnsau khi quan sátbaseline,gold696sửasaupháthiệnsai cặp,nguồn/budget/hardwarekhác. KhônggọiđồngnhấtCrossEncoder/Union722hoặctestUnionđộclập. Thay reference không chứng minhmodeltốthơn; câu696vẫncầnđánhgiágroundingnếukiểmtrachấtlượngpháplý.','',
           'Giữnguyênmetricgốc(kểcảTokenF1),khônggensinh/chấmLLM,khôngre-embedtronglượttổnghợp; dùng native per-row metricsđãlưuvàđiểm696đãtínhvớireferencefrozen. Khôngthaydefaultdataset/checkpoint hoặc artifactcũ.','',
           'CSVchính: mixed_722_goldfix696_scored.csv; CSVđốichiếugiữgoldgốc: mixed_722_original_gold_scored.csv. Câu696có generation_sample_key cũ và evaluation_sample_key mới; source_result_file giữ nguồn generation, metric_source_file ghi nguồn điểm mới. Report/source_manifest/validation giữ lineage và tách ảnhhưởngđápánmới/goldsửa.','']
    (OUT/'RESULTS.md').write_text('\n'.join(text),encoding='utf-8')
    atomic_json(ROOT/'runs/system_722_results_latest.json',{'report_folder':str(OUT.relative_to(ROOT)),
        'n_unique':722,'methods':report['methods'],'homogeneous':False,'reference_version':'goldfix696_v1',
        'union_pending':[520,610,634],'original_crossencoder_report_folder':'runs/system_722_crossencoder_complete_20261214_190317',
        'previous_report_folder':str(PREVIOUS.relative_to(ROOT))})
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()

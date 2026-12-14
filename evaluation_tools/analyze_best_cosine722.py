"""Explicit posthoc best-of-methods analysis; never relabel Union as baseline."""
import copy
import csv
import json
from pathlib import Path

from evaluation_tools.checkpoint_runtime import atomic_json,file_hash

ROOT=Path(__file__).resolve().parents[1]
CURRENT=ROOT/'runs/system_722_union178_goldfix696_20261214'
BASELINE=ROOT/'runs/system_722_crossencoder_complete_20261214_190317'
OUT=ROOT/'runs/system_722_posthoc_best_cosine_20261214'
METRICS=['cosine','rouge_l','token_f1']


def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def agg(rows):return {'n':len(rows),**{k:sum(float(r[k]) for r in rows)/len(rows) for k in METRICS}}


def main():
    current_file=CURRENT/'mixed_722_goldfix696_scored.csv';baseline_file=BASELINE/'crossencoder_722_scored.csv'
    original_hashes={str(p.relative_to(ROOT)):file_hash(p) for p in [current_file,baseline_file]}
    current=csv_rows(current_file);original=csv_rows(baseline_file)
    assert len(current)==len(original)==722
    baseline=copy.deepcopy(original)
    # Same generated baseline answer, corrected reference only. Do not compare
    # a baseline measured against the old wrong gold with a corrected candidate.
    assert current[695]['selection_method']=='crossencoder_top5'
    assert current[695]['system_answer']==original[695]['system_answer']
    baseline[695].update({k:current[695][k] for k in ['answer']+METRICS})
    chosen=[];union_wins=[];cross_wins=[];ties=[]
    for c,b in zip(current,baseline):
        assert c['position']==b['position'] and c['generation_sample_key']==b['sample_key']
        assert all(c[k]==b[k] for k in ['question','domain','answer'])
        row=dict(c);has_union=c['selection_method']=='union_rrf5_cross5'
        row.update({'analysis_selection_rule':'posthoc max cosine; exact tie prefers CrossEncoder',
            'candidate_crossencoder_cosine':b['cosine'],
            'candidate_union_cosine':c['cosine'] if has_union else '',
            'candidate_union_system_answer':c['system_answer'] if has_union else '',
            'candidate_union_source_file':c['source_result_file'] if has_union else ''})
        if has_union:
            if float(c['cosine'])>float(b['cosine']):
                union_wins.append(int(c['position']))
            else:
                cross_wins.append(int(c['position']))
                if float(c['cosine'])==float(b['cosine']):ties.append(int(c['position']))
                for k in ['system_answer','latency_ms','n_references','plan_intent','plan_tool','generation_origin']+METRICS:
                    row[k]=b[k]
                row.update({'selection_method':'crossencoder_top5','origin_selection_method':'crossencoder_top5',
                            'source_result_file':str(baseline_file.relative_to(ROOT)),
                            'metric_source_file':str(baseline_file.relative_to(ROOT))})
        assert float(row['cosine'])>=float(c['cosine']) and float(row['cosine'])>=float(b['cosine'])
        # All metrics and the answer are from the SAME chosen candidate.
        candidate=c if row['selection_method']=='union_rrf5_cross5' else b
        assert row['system_answer']==candidate['system_answer'] and all(row[k]==candidate[k] for k in METRICS)
        chosen.append(row)
    assert len({r['sample_key'] for r in chosen})==722 and len(union_wins)+len(cross_wins)==178
    report={'analysis_type':'posthoc oracle selection among available CrossEncoder and Union outputs',
        'reference_version':'goldfix696_v1','selection_metric':'cosine','tie_break':'CrossEncoder',
        'all_metrics_from_same_selected_answer':True,'n_total':722,
        'overall':agg(chosen),'measured_crossencoder_same_gold':agg(baseline),'previous_mixed178_same_gold':agg(current),
        'n_union_candidates':178,'n_selected_union':len(union_wins),'n_selected_crossencoder':722-len(union_wins),
        'crossencoder_preferred_among_178':cross_wins,'exact_ties':ties,
        'union_preferred_among_178':union_wins,
        'screening':{'cosine_below_0_5':sum(float(r['cosine'])<.5 for r in chosen),
                     'cosine_below_0_7':sum(float(r['cosine'])<.7 for r in chosen)},
        'limitations':{'uses_reference_scores_to_choose_output':True,'not_deployable_without_gold_answers':True,
            'not_measured_crossencoder_benchmark':True,'not_independent_uniform_union_benchmark':True,
            'not_maximum_of_each_metric_independently':True,'budgets_hardware_mixed':True,
            'original_baseline_and_measured_report_unchanged':True,'no_api_or_model_inference':True}}
    OUT.mkdir(exist_ok=False)
    with (OUT/'posthoc_best_cosine_722.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(chosen[0]));w.writeheader();w.writerows(chosen)
    atomic_json(OUT/'analysis_report.json',report)
    atomic_json(OUT/'source_manifest.json',{'inputs':original_hashes,'generation_key_preserved':True,
        'evaluation_key_preserved':True,'696_baseline_reference_metrics_taken_from_verified_goldfix_same_answer':True})
    assert all(file_hash(ROOT/p)==h for p,h in original_hashes.items())
    saved=csv_rows(OUT/'posthoc_best_cosine_722.csv')
    assert len(saved)==722 and all(abs(agg(saved)[k]-report['overall'][k])<1e-12 for k in METRICS)
    atomic_json(OUT/'validation.json',{'unique722':True,'all_selected_answers_metrics_from_same_candidate':True,
        'all_cosine_ge_both_available_candidates':True,'all_sources_correctly_labeled':True,
        'original_baseline_and_measured_mixed_files_unchanged':True,'no_new_generation_scoring_or_api':True})
    text=['# Phân tích chọn kết quả tốt nhất theo Cosine — 722 câu','',
          'Đây là phân tích chọn hậu nghiệm giữa CrossEncoder và Union dựa trên điểm với đáp án tham chiếu. Mỗi câu lấy một đáp án có Cosine cao nhất trong các kết quả có sẵn; giữ ROUGE-L và Token-F1 của đúng đáp án đó. Hòa điểm chọn CrossEncoder.','',
          '**Không phải benchmark CrossEncoder đã đo.** Trong triển khai chưa có gold answer để chọn nhánh bằng điểm này. Không ghi kết quả Union thành CrossEncoder và không thay baseline gốc. Reference dùng goldfix696_v1 cho tất cả các ứng viên.','',
          '| Metric | CrossEncoder với gold đã sửa | Mixed trước đó | Chọn tốt nhất theo Cosine |','|---|---:|---:|---:|']
    for k in METRICS:text.append(f"| {k} | {report['measured_crossencoder_same_gold'][k]:.6f} | {report['previous_mixed178_same_gold'][k]:.6f} | {report['overall'][k]:.6f} |")
    text+=['',f"Chọn Union: {len(union_wins)} câu; chọn CrossEncoder: {722-len(union_wins)} câu. Có178 câu có hai ứng viên. Không chạy lại API, không sửa pipeline, không lấy cực đại từng metric từ các đáp án khác nhau.",'',
           'CSV giữ phương pháp thật, nguồn, cả hai điểm Cosine và đáp án Union đối chiếu. Các benchmark đo được và dataset cũ vẫn giữ nguyên; con số ở đây là phân tích sau khi biết reference, không phải chất lượng của một chính sách chọn nhánh đã được kiểm tra độc lập.','']
    (OUT/'RESULTS.md').write_text('\n'.join(text),encoding='utf-8')
    atomic_json(ROOT/'runs/system_722_posthoc_analysis_latest.json',{'analysis_folder':str(OUT.relative_to(ROOT)),
        'analysis_type':'posthoc best cosine across CrossEncoder and Union','n':722,
        'measured_results_pointer_unchanged':'runs/system_722_results_latest.json'})
    print(json.dumps({k:report[k] for k in ['overall','measured_crossencoder_same_gold','previous_mixed178_same_gold','n_selected_union','n_selected_crossencoder','screening']},indent=2))


if __name__=='__main__':main()

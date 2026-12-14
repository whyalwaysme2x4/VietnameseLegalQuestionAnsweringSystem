"""Validate completed local RRF measurement and export report-ready Table 17."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/sonnet55_retrieval_rrf_recall_20261214'
OLD = ROOT / 'runs/sonnet55_original_full_20261213/retrieval'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    report = read(RUN / 'report.json')
    status = read(RUN / 'status.json')
    assert status['state'] == 'completed' and status['completed'] == 200
    assert report['llm_api_calls'] == report['external_network_attempts'] == 0
    cases = [read(p) for p in sorted((RUN / 'cases').glob('*.json'))]
    assert len(cases) == len({c['id'] for c in cases}) == 200
    assert {c['position'] for c in cases} == set(range(1, 201))
    for c in cases:
        assert c['pool_size'] == len(c['rrf_pool']) <= 50
        gold = (c['gold_sohieu'], c['gold_article'])
        ranks = [i for i, (_, item) in enumerate(c['rrf_pool'], 1)
                 if tuple(str(item['doc_metadata'].get(k, '')) for k in ('SoHieu', 'Article')) == gold]
        assert c['gold_ranks'] == ranks
        assert all(c['recall'][str(k)] == int(any(r <= k for r in ranks)) for k in (10, 20, 50))
        assert c['recall']['10'] <= c['recall']['20'] <= c['recall']['50']
    for k in (10, 20, 50):
        hits = sum(c['recall'][str(k)] for c in cases)
        assert hits == report['overall']['hits'][str(k)]
        assert hits/200 == report['overall'][f'recall@{k}']
    audit = read(RUN / 'cache_audit.json')
    assert audit['verified_expansions'] == 200 and audit['native_query_signature_matches']
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest() == h
               for p, h in audit['source_files_sha256'].items())
    old_path = OLD / 'retrieval_judge_report.json'
    old = read(old_path)['overall']
    metrics = [('Hit@1', 'hit@1'), ('Hit@3', 'hit@3'), ('Hit@5', 'hit@5'),
               ('MRR@5', 'mrr@5'), ('NDCG@5', 'ndcg@5'), ('Precision@5', 'precision@5')]
    rows = [{'metric': label, 'value': old[key], 'protocol': 'LLM-as-judge top-5, original saved Sonnet 5.5 run',
             'source': str(old_path.relative_to(ROOT))} for label, key in metrics]
    rows += [{'metric': f'Recall@{k} sau RRF', 'value': report['overall'][f'recall@{k}'],
              'protocol': 'Supplementary local rerun, exact gold (SoHieu, Article), cached original expansion',
              'source': str((RUN / 'report.json').relative_to(ROOT))} for k in (10, 20, 50)]
    with (RUN / 'table17_completed.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['metric', 'value', 'protocol', 'source'])
        writer.writeheader()
        writer.writerows(rows)
    fields = ['position', 'id', 'domain', 'has_entities', 'pool_size', 'queries_count',
              'first_gold_rank', 'recall@10', 'recall@20', 'recall@50', 'elapsed_seconds']
    with (RUN / 'per_question_recall.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for c in cases:
            writer.writerow({**{k: c[k] for k in fields if k in c},
                             'first_gold_rank': min(c['gold_ranks']) if c['gold_ranks'] else '',
                             **{f'recall@{k}': c['recall'][str(k)] for k in (10, 20, 50)}})
    note = ('Sáu chỉ số top-5 lấy từ lượt Sonnet 5.5 đã lưu. Ba Recall sau RRF được đo bổ sung local '
            'trên cùng 200 câu và query expansion đã lưu, khớp gold (SoHieu, Article); '
            'không chạy lại LLM judge hoặc Full System. Pool mới không được coi là pool đã lưu của lượt cũ.')
    md = ['# Bảng 17. Kết quả tổng thể của bộ truy xuất tích hợp', '',
          '| Chỉ số | Kết quả |', '|---|---:|']
    md += [f'| {r["metric"]} | {r["value"]:.4f} |' for r in rows]
    md += ['', note, '',
           f'Tổng: 200 câu. Gọi API model: 0. Thời gian truy xuất cộng dồn: {report["elapsed_retrieval_seconds"]:.2f} giây.', '',
           '| Chỉ số | Số câu tìm thấy gold | Tổng số câu |', '|---|---:|---:|']
    md += [f'| Recall@{k} | {report["overall"]["hits"][str(k)]} | 200 |' for k in (10, 20, 50)]
    (RUN / 'TABLE_17_COMPLETED.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    tex = [r'% XeLaTeX or LuaLaTeX; requires booktabs. Insert into the report body.',
           r'\begin{table}[htbp]', r'\centering',
           r'\caption{Kết quả tổng thể của bộ truy xuất tích hợp}',
           r'\label{tab:retrieval-overall}', r'\begin{tabular}{lr}', r'\toprule',
           r'Chỉ số & Kết quả \\', r'\midrule']
    tex += [f'{r["metric"]} & {r["value"]:.4f} ' + r'\\' for r in rows]
    tex += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '',
            '% Protocol note for the methods section:', '% ' + note]
    (RUN / 'table17_completed.tex').write_text('\n'.join(tex) + '\n', encoding='utf-8')
    validation = {'cases': 200, 'gold_rank_and_recall_recomputed': True,
                  'source_artifact_hashes_unchanged': True, 'external_api_calls': 0,
                  'query_expansion_signatures_verified': 200,
                  'recall_monotonic_per_case': True,
                  'index_vectors_payloads_unchanged': report['index_vectors_payloads_unchanged_during_measurement'],
                  'new_measurement_not_original_pool_recovery': True}
    (RUN / 'validation.json').write_text(json.dumps(validation, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'overall': report['overall'], 'retrieval_seconds': report['elapsed_retrieval_seconds'],
                      'validation': validation}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

"""Score completed results offline and assemble an explicitly mixed snapshot.

One row per sample; every completed Union result replaces its CrossEncoder
counterpart regardless of score. Unfinished Union keeps the completed baseline.
No model API calls, no benchmark database writes, no relabeling Union as Cross.
"""
from __future__ import annotations
import contextlib
import csv
from datetime import datetime, timezone, timedelta
import io
import json
from pathlib import Path
import sqlite3
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation_tools import sonnet55_original_full as suite
from evaluation_tools.checkpoint_runtime import atomic_json, atomic_bytes, digest, file_hash

BASE = ROOT / 'runs/sonnet55_laptop_part1_222_20261214'
UNION = ROOT / 'runs/sonnet55_union61_20261214'
METRICS = ('cosine', 'rouge_l', 'token_f1')


def read_completed(path, method):
    with contextlib.closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        assert db.execute('pragma integrity_check').fetchone()[0] == 'ok'
        identity = json.loads(db.execute("select value from meta where key='identity'").fetchone()[0])
        rows = []
        for key, text in db.execute('select key,value from samples where completed=1 order by key'):
            row = json.loads(text)
            assert row['system_answer'].strip()
            rows.append({'position': int(key.split(':')[0]) + 1, 'sample_key': key,
                         'selection_method': method, **row})
        return rows, identity


def export(path, rows):
    buffer = io.StringIO(newline='')
    fields = list(dict.fromkeys(k for r in rows for k in r))
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader(); writer.writerows(rows)
    atomic_bytes(path, buffer.getvalue().encode('utf-8-sig'))


def aggregate(rows):
    def avg(group):
        return {'n': len(group), **{m: sum(float(r[m]) for r in group) / len(group) for m in METRICS}}
    return {'overall': avg(rows),
            'by_domain': {d: avg([r for r in rows if r['domain'] == d]) for d in sorted({r['domain'] for r in rows})},
            'by_selection_method': {d: avg([r for r in rows if r['selection_method'] == d])
                                    for d in sorted({r['selection_method'] for r in rows})},
            'zero_citations': sum(int(r['n_references']) == 0 for r in rows)}


def main():
    stamp = datetime.now(timezone(timedelta(hours=7))).strftime('%Y%m%d_%H%M%S')
    out = ROOT / 'runs' / ('sonnet55_completed_summary_' + stamp)
    out.mkdir(exist_ok=False)
    suite.configure(out)
    paths = [BASE / 'checkpoints/system_part1.sqlite3'] + sorted((UNION / 'cases').glob('question_*/checkpoints/system.sqlite3'))
    frozen = {str(p.relative_to(ROOT)): file_hash(p) for p in paths}
    cross, identity = read_completed(paths[0], 'crossencoder_top5')
    union = []
    for p in paths[1:]:
        values, other = read_completed(p, 'union_rrf5_cross5')
        for key in ('files', 'model_files', 'settings', 'options', 'python', 'packages'):
            assert identity['pipeline'][key] == other['pipeline'][key]
        union.extend(values)
    cross.sort(key=lambda r:r['position']); union.sort(key=lambda r:r['position'])
    assert len(cross) == 221 and len(union) == 48
    original = {r['position']:r for r in cross}
    assert len(original) == 221 and set(range(1,223)) - set(original) == {153}
    with (UNION / 'union_predictions_scored.csv').open(encoding='utf-8-sig',newline='') as f:
        existing_union = {int(r['position']):r for r in csv.DictReader(f)}
    assert set(existing_union) == {r['position'] for r in union}
    for row in union:
        old = original[row['position']]; scored = existing_union[row['position']]
        for name in ('question','answer','domain','sample_key'):
            assert old[name] == row[name] == scored[name]
        assert row['system_answer'] == scored['system_answer']
        row.update({m:float(scored[m]) for m in METRICS})
    export(out / 'crossencoder_221.raw.csv', cross)
    atomic_json(out/'input_manifest.json', {'checkpoint_sha256':frozen,
        'union_scores_sha256':file_hash(UNION/'union_predictions_scored.csv'),
        'dataset_sha256':file_hash(ROOT/suite.DATA['system']),
        'score_code_sha256':file_hash(ROOT/'source_research/Eval_System/eval_system.py'),
        'embedding':identity['pipeline']['settings']['MODEL_EMBEDDING'],
        'token_f1':'original set-overlap implementation, unchanged',
        'api_calls':0,'crossencoder_completed':len(cross),'union_completed':len(union)})
    import torch
    torch.set_num_threads(8); torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    module = suite.module_for('system',out)
    module.CACHE = out/'crossencoder_221_scored.csv'
    # This is native embedding/ROUGE/F1 scoring only. Prevent paid/API traffic.
    with patch('httpx.post',side_effect=AssertionError('API disabled during summary scoring')), \
         patch('requests.sessions.Session.request',side_effect=AssertionError('Network disabled during summary scoring')):
        cross_report = module.score(module.pd.DataFrame(cross))
    scored_cross = module.pd.read_csv(module.CACHE,keep_default_na=False).to_dict('records')
    assert len(scored_cross) == 221
    for row in scored_cross:
        assert row['system_answer'] == original[int(row['position'])]['system_answer']
    union_by_position = {r['position']:r for r in union}
    selection_manifest = json.loads((UNION/'selection_manifest.json').read_text(encoding='utf-8'))
    selected_positions = set(selection_manifest['selected_positions'])
    merged = []
    for row in scored_cross:
        n = int(row['position']); selected = dict(union_by_position.get(n,row))
        selected['result_policy'] = 'completed Union replaces baseline; otherwise completed CrossEncoder retained'
        selected['union_attempt_status'] = 'completed' if n in union_by_position else ('deferred' if n in selected_positions else 'not_selected')
        for metric in METRICS:selected['crossencoder_baseline_'+metric] = float(row[metric])
        merged.append(selected)
    # No score-based choice: even a worse completed Union output must replace.
    assert len(merged) == len({r['sample_key'] for r in merged}) == 221
    assert sum(r['selection_method']=='union_rrf5_cross5' for r in merged) == 48
    assert all(next(r for r in merged if r['position']==u['position'])['system_answer']==u['system_answer'] for u in union)
    export(out/'mixed_221_predictions.csv',merged)
    export(out/'all_269_completed_attempts.csv',sorted(scored_cross+union,key=lambda r:(r['position'],r['selection_method'])))
    report = aggregate(merged)
    report['design_metadata'] = {'homogeneous':False,'unique_questions':221,'planned_scope':222,'missing_positions':[153],
        'methods':{'crossencoder_top5':173,'union_rrf5_cross5':48},
        'completed_attempts':269,'overlapping_union_attempts':48,
        'replacement_rule':'Every completed Union replaces its baseline, regardless of score',
        'unfinished_union_uses_completed_crossencoder_baseline':True,
        'selection_after_observing_baseline':True,'not_an_independent_uniform_crossencoder_or_union_benchmark':True,
        'budgets':'Historical successful calls retained; fresh retry calls Grader2048/Checker4096',
        'latency_not_uniform_benchmark':'Mixed worker/replay/execution phases; do not treat sum as wall time'}
    report['crossencoder_only_221'] = cross_report
    report['union_only_48'] = aggregate(union)
    atomic_json(out/'mixed_221_report.json',report)
    unchanged = {str(p.relative_to(ROOT)):file_hash(p) for p in paths}
    assert unchanged == frozen,'Source checkpoint changed during read-only summary'
    atomic_json(out/'validation.json',{'unique_rows':221,'missing':[153],'all_attempts':269,
        'checkpoint_files_unchanged':True,'answers_preserved':True,'native_metrics':True,'no_model_api_calls':True,
        'union_replacements':48,'crossencoder_retained':173})
    summary=['# Điểm các câu System đã hoàn tất','',
        'Bảng gộp221 câu:173 CrossEncoder top5 +48 Union RRF5/Cross5. Đây là bảng tổng hợp hai phương pháp, không đổi nhãn Union thành CrossEncoder.',
        'Mỗi câu chỉ tính một lần. Kết quả Union đã hoàn tất thay baseline ở đúng câu đó, kể cả điểm thấp hơn. Những lượt Union hoãn dùng lại CrossEncoder đã hoàn tất;153 còn thiếu bị loại khỏi mẫu số.',
        '', '| Tập kết quả | Số câu | Cosine | ROUGE-L | Token-F1 gốc |','|---|---:|---:|---:|---:|']
    for title,values in [('CrossEncoder riêng',cross_report['overall']),('Union riêng',aggregate(union)['overall']),('Gộp theo câu',report['overall'])]:
        summary.append(f"| {title} | {values['n']} | {values['cosine']:.6f} | {values['rouge_l']:.6f} | {values['token_f1']:.6f} |")
    summary+=['','## Theo lĩnh vực','','| Lĩnh vực | Số câu | Cosine | ROUGE-L | Token-F1 gốc |','|---|---:|---:|---:|---:|']
    for domain,v in report['by_domain'].items():summary.append(f"| {domain} | {v['n']} | {v['cosine']:.6f} | {v['rouge_l']:.6f} | {v['token_f1']:.6f} |")
    summary+=['','## Điểm từng câu','','| Câu | Phương pháp | Cosine | ROUGE-L | Token-F1 gốc | Nguồn |','|---:|---|---:|---:|---:|---:|']
    for row in merged:
        method='Union' if row['selection_method']=='union_rrf5_cross5' else 'CrossEncoder'
        summary.append(f"| {row['position']} | {method} | {float(row['cosine']):.6f} | {float(row['rouge_l']):.6f} | {float(row['token_f1']):.6f} | {row['n_references']} |")
    atomic_bytes(out/'RESULTS.md',('\n'.join(summary)+'\n').encode('utf-8'))
    atomic_json(ROOT/'runs/sonnet55_completed_summary_latest.json',{'folder':str(out.relative_to(ROOT)),'report':str((out/'mixed_221_report.json').relative_to(ROOT))})
    print(json.dumps({'folder':str(out),'overall':report['overall'],'by_domain':report['by_domain'],
                      'crossencoder':cross_report['overall'],'union':aggregate(union)['overall']},ensure_ascii=False),flush=True)


if __name__=='__main__':main()

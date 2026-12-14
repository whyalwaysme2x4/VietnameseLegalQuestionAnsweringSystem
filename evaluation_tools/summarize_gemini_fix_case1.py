"""Offline report from native scored outputs; no API calls or metric changes."""
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import statistics

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/gemini_hydrogen_fix_case1_20261213'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    assert read(RUN / 'status.json')['state'] == 'completed'
    scope = read(RUN / 'scope.json')
    with (RUN / 'predictions.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    with (ROOT / 'source_research/Eval_System/eval_system_dataset.csv').open(encoding='utf-8', newline='') as f:
        expected = list(csv.DictReader(f))[:1]
    assert len(rows) == 1
    assert [(r['question'], r['answer']) for r in rows] == [(r['question'], r['answer']) for r in expected]
    receipt = {}
    with sqlite3.connect(RUN / 'checkpoints/system_part1.sqlite3') as db:
        assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        keys = [r[0] for r in db.execute('SELECT key FROM samples WHERE completed=1 ORDER BY key')]
        assert keys == scope['keys']
        identity = json.loads(db.execute("SELECT value FROM meta WHERE key='identity'").fetchone()[0])
        changed = [name for name, sha in identity['pipeline']['files'].items()
                   if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != sha]
        assert not changed, changed
        receipt.update(system_checkpoint_integrity='ok', completed_positions=[1],
                       pipeline_files_checked=len(identity['pipeline']['files']), changed_pipeline_files=changed,
                       partial_replay_samples=json.loads(db.execute("SELECT value FROM meta WHERE key='partial_replay_samples'").fetchone()[0]))
    with sqlite3.connect(RUN / 'checkpoints/api_dispatch.sqlite3') as db:
        assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        assert db.execute('SELECT count(*) FROM network_attempts WHERE ended IS NULL').fetchone()[0] == 0
        receipt['http_status_counts_including_prior_key_failure'] = dict(db.execute(
            'SELECT http_status,count(*) FROM network_attempts GROUP BY http_status'))
        receipt['unfinished_http_requests'] = 0
    metadata = []
    for f in (RUN / 'observations').rglob('call_*.json'):
        item = read(f)
        if item.get('usage') is not None:
            item['question_number'] = int(f.parts[-4].split('_')[-1])
            metadata.append(item)
    flags = []
    for item in metadata:
        if item.get('finish_reason') == 'length' and item.get('content', {}).get('empty'):
            flags.append({'question': item['question_number'], 'ordinal': item['ordinal'],
                          'max_tokens': item['request']['max_tokens']})
    receipt['empty_length_limited_outputs'] = flags
    receipt['length_limited_outputs'] = [
        {'question': m['question_number'], 'ordinal': m['ordinal'],
         'max_tokens': m['request']['max_tokens'], 'content_shape': m.get('content')}
        for m in metadata if m.get('finish_reason') == 'length']
    receipt['successful_api_calls'] = len(metadata)
    receipt['usage'] = {k: sum(m['usage'].get(k, 0) for m in metadata)
                        for k in ['prompt_tokens', 'completion_tokens', 'total_tokens']}
    report = read(RUN / 'report.json')
    for metric in ['cosine', 'rouge_l', 'token_f1']:
        assert abs(statistics.mean(float(r[metric]) for r in rows) - report['overall'][metric]) < 1e-10
    times = [int(r['latency_ms']) / 1000 for r in rows]
    receipt['mean_latency_seconds'] = statistics.mean(times)
    receipt['total_pipeline_seconds'] = sum(times)
    receipt['latency_is_fresh_run'] = not bool(receipt['partial_replay_samples'])
    receipt['scoring'] = 'unmodified native scorer; no Codex subjective metric scores'
    (RUN / 'completion_receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# Gemini 4 Hydrogen — câu 1, Grader/Checker low/4096, rerank tắt', '',
             '| Câu | Giây | Cosine | ROUGE-L | Token-F1 gốc | Nguồn |',
             '|---|---:|---:|---:|---:|---:|']
    for i, r in enumerate(rows):
        lines.append(f"| {i+1} | {times[i]:.3f} | {float(r['cosine']):.4f} | {float(r['rouge_l']):.4f} | {float(r['token_f1']):.4f} | {r['n_references']} |")
    o = report['overall']
    lines += [f"| Trung bình | {statistics.mean(times):.3f} | {o['cosine']:.4f} | {o['rouge_l']:.4f} | {o['token_f1']:.4f} | |", '',
              'Native latency tính toàn pipeline từng câu, không gồm nạp model và chấm metric offline. Câu 1 gồm khoảng 60 giây cooldown lúc runner bắt đầu; không trừ khỏi số đo gốc.', '',
              'Chỉ Grader/Checker dùng reasoning_effort=low, max_tokens=4096. Các agent khác giữ cấu hình gốc. Response cắt/rỗng bị từ chối, không được chấm thành câu hoàn tất.', '',
              'Điểm do code gốc tính (embedding Cosine, ROUGE-L, Token-F1 gốc), không phải Codex tự chấm. Đây là pilot 1 câu, không đại diện toàn bộ benchmark.', '',
              'Mọi prompt, model weights, dữ liệu, pipeline ngoài việc tắt rerank đã chốt, và cách tính metric giữ nguyên. Không có API calls khi tạo báo cáo này.']
    if receipt['partial_replay_samples']:
        lines += ['', 'Lưu ý thời gian: mẫu đã resume từ checkpoint sau sự cố. latency_ms chỉ ghi thời gian lần tiếp tục có replay/cooldown, không phải thời gian chạy mới toàn pipeline. Không dùng con số này để so tốc độ model.']
    (RUN / 'BENCHMARK_CASE1.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'report': report, 'times_seconds': times, 'receipt': receipt}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

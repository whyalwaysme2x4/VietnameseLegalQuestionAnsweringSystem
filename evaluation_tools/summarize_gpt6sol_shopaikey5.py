"""Offline report from native scored outputs; no API calls or metric changes."""
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import statistics

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/gpt6sol_shopaikey_original5_20261213'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    assert read(RUN / 'status.json')['state'] == 'completed'
    scope = read(RUN / 'scope.json')
    with (RUN / 'predictions.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    with (ROOT / 'source_research/Eval_System/eval_system_dataset.csv').open(encoding='utf-8', newline='') as f:
        expected = list(csv.DictReader(f))[:5]
    assert len(rows) == 5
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
        receipt.update(system_checkpoint_integrity='ok', completed_positions=[1, 2, 3, 4, 5],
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
    receipt['per_question_usage'] = [
        {'question': i, 'api_calls': sum(m['question_number'] == i for m in metadata),
         **{k: sum(m['usage'].get(k, 0) for m in metadata if m['question_number'] == i)
            for k in ['prompt_tokens','completion_tokens','total_tokens']}}
        for i in range(1, 6)]
    receipt['usage'] = {k: sum(m['usage'].get(k, 0) for m in metadata)
                        for k in ['prompt_tokens', 'completion_tokens', 'total_tokens']}
    report = read(RUN / 'report.json')
    for metric in ['cosine', 'rouge_l', 'token_f1']:
        assert abs(statistics.mean(float(r[metric]) for r in rows) - report['overall'][metric]) < 1e-10
    times = [int(r['latency_ms']) / 1000 for r in rows]
    receipt['mean_latency_seconds'] = statistics.mean(times)
    receipt['total_pipeline_seconds'] = sum(times)
    receipt['latency_is_fresh_run'] = not bool(receipt['partial_replay_samples'])
    receipt['per_question_latency'] = [
        {'question': i + 1, 'seconds_recorded': times[i],
         'fresh_run': scope['keys'][i] not in receipt['partial_replay_samples']}
        for i in range(5)]
    receipt['scoring'] = 'unmodified native scorer; no Codex subjective metric scores'
    (RUN / 'completion_receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# GPT 6 Sol / ShopAIKey — 5 câu System gốc, rerank tắt', '',
             '| Câu | Giây | Cosine | ROUGE-L | Token-F1 gốc | Nguồn |',
             '|---|---:|---:|---:|---:|---:|']
    for i, r in enumerate(rows):
        lines.append(f"| {i+1} | {times[i]:.3f} | {float(r['cosine']):.4f} | {float(r['rouge_l']):.4f} | {float(r['token_f1']):.4f} | {r['n_references']} |")
    o = report['overall']
    lines += [f"| Trung bình | {statistics.mean(times):.3f} | {o['cosine']:.4f} | {o['rouge_l']:.4f} | {o['token_f1']:.4f} | |", '',
              'Native latency tính toàn pipeline từng câu, không gồm nạp model và chấm metric offline. Câu 1 gồm khoảng 60 giây cooldown lúc runner bắt đầu; không trừ khỏi số đo gốc.', '',
              'Giữ nguyên ngân sách sinh gốc và không ghi đè thinking. Các trường hợp cắt output/nội dung rỗng bị adapter từ chối, không chấm thành câu hoàn tất. Usage thực tế của nhà cung cấp được lưu nếu có.', '',
              'Điểm do code gốc tính (embedding Cosine, ROUGE-L, Token-F1 gốc), không phải Codex tự chấm. Đây là pilot 5 câu, không đại diện toàn bộ benchmark.', '',
              'Mọi prompt, model weights, dữ liệu, pipeline ngoài việc tắt rerank đã chốt, và cách tính metric giữ nguyên. Không có API calls khi tạo báo cáo này.']
    if receipt['partial_replay_samples']:
        lines += ['', 'Lưu ý: câu có fresh_run=false trong completion_receipt.json đã tiếp tục từ checkpoint sau sự cố; latency_ms chỉ phản ánh lần tiếp tục có replay, không phải thời gian chạy mới toàn pipeline. Không dùng thời gian trung bình gồm các câu này để so tốc độ model.']
    (RUN / 'BENCHMARK_FIRST5.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'report': report, 'times_seconds': times, 'receipt': receipt}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

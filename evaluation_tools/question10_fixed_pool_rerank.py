"""Read-only local comparison: fixed queries/pools, native RRF vs CrossEncoder."""
import csv
import gc
import json
import os
from pathlib import Path
import re
import socket
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation_tools.checkpoint_runtime import atomic_json, atomic_bytes, digest, file_hash, unpack
from evaluation_tools.original20_rerank_ab import configure, audit

OUT = ROOT / 'runs/question10_fixed_pool_comparison_20261213'
SONNET_ON = ROOT / 'runs/claude_sonnet55_question10_with_rerank_20261213'
SONNET_OFF = ROOT / 'runs/claude_sonnet55_compat_refusal10_20261213/cases/question_10'
GPT = ROOT / 'runs/gpt62sol_rerun10_11_20261213T134736/question10_rrf_diagnosis'
TARGETS = {
    'HNGD8': ('52/2014/QH13', 8, 'Điều kiện kết hôn / không thừa nhận cùng giới'),
    'HNGD9': ('52/2014/QH13', 9, 'Đăng ký kết hôn'),
    'HNGD53': ('52/2014/QH13', 53, 'Thụ lý yêu cầu ly hôn'),
    'Adoption8': ('52/2010/QH12', 8, 'Một người độc thân hoặc cả hai người là vợ chồng'),
    'HNGD5': ('52/2014/QH13', 5, 'Bảo vệ chế độ hôn nhân / hành vi bị cấm'),
    'Adoption14': ('52/2010/QH12', 14, 'Điều kiện người nhận con nuôi'),
}


def phase(state, **extra):
    atomic_json(OUT / 'status.json', {'state': state, 'pid': os.getpid(), 'updated_unix': time.time(), **extra})


def clean(text):
    for old, new in [('_', ' '), (' .', '.'), (' ,', ','), (' !', '!'), (' ?', '?'), (' :', ':'), (' ;', ';')]:
        text = text.replace(old, new)
    return text


def target(metadata):
    match = re.match(r'Điều\s+(\d+)\b', metadata.get('Article', ''))
    article = int(match.group(1)) if match else None
    return [key for key, (doc, number, _) in TARGETS.items()
            if metadata.get('SoHieu') == doc and article == number]


def identifier(metadata):
    return metadata.get('_id')


def sonnet_inputs(folder):
    from source.function.utils_shared import clean_code_fence_safe, clean_generated_queries
    c = sqlite3.connect((folder / 'checkpoints/system_part1.sqlite3').resolve().as_uri() + '?mode=ro', uri=True)
    try:
        assert c.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        calls = dict(c.execute('select ordinal,response from calls where active=1 order by id'))
        plan = json.loads(clean_code_fence_safe(calls[0]))
        grades = [json.loads(clean_code_fence_safe(calls[n])) for n in [2, 4]]
        rounds = []
        for iteration, ordinal in [(1, 1), (2, 3)]:
            query = plan['rewritten_query'] if iteration == 1 else grades[0]['suggested_query']
            variants = [query] + clean_generated_queries(calls[ordinal].strip().split('\n'))
            raw = c.execute("select value from steps where active=1 and name='rag_retrieve_rerank' and ordinal=? order by id desc limit 1", (ordinal,)).fetchone()
            expected = unpack(json.loads(raw[0]))
            rounds.append({'iteration': iteration, 'query': query, 'queries': variants,
                           'entities': plan.get('entities'), 'recorded_top5': expected,
                           'grader_score': grades[iteration-1]['relevance_score']})
        return rounds
    finally:
        c.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    configure(OUT)
    phase('preflight')
    protected = [ROOT / name for name in [
        'source/rerank/utils_rerank.py', 'source/model/rerank_model_finetune.py',
        'source/core/gemini_prompting.yaml', 'source/agent/orchestrator.py',
        'source_research/Eval_System/eval_system_dataset.csv']]
    protected += [f / 'checkpoints/system_part1.sqlite3' for f in [SONNET_ON, SONNET_OFF]]
    before = {str(p.relative_to(ROOT)): file_hash(p) for p in protected}
    atomic_json(OUT / 'preflight.json', {'source_audit': audit(), 'protected_sha256': before, 'llm_api_calls': 0})
    # Only local Qdrant reads are allowed. HF models must already be cached.
    original_connect = socket.socket.connect
    def connect(sock, address):
        if isinstance(address, tuple) and address[0] not in ('127.0.0.1', '::1', 'localhost'):
            raise RuntimeError('External network disabled in fixed-pool diagnostic')
        return original_connect(sock, address)
    socket.socket.connect = connect
    import torch
    torch.set_num_threads(1)
    from pyvi import ViTokenizer
    from source.core.config import Settings
    from source.model.embedding_model import Sentences_Transformer_Embedding
    from source.data.vectordb.qdrant import Qdrant_Vector
    from source.search.utils_search import Qdrant_Utils
    from source.rerank.utils_rerank import RRFOnly_Utils
    from source.model.rerank_model_finetune import RerankModelFinetune
    settings = Settings()
    phase('loading_original_embedding')
    embedding = Sentences_Transformer_Embedding(settings)
    search = Qdrant_Utils(Qdrant_Vector(settings, embedding))
    fusion = RRFOnly_Utils()
    pools = []
    for label, folder in [('sonnet_on', SONNET_ON), ('sonnet_off', SONNET_OFF)]:
        for r in sonnet_inputs(folder):
            phase('reconstructing_pool', source=label, iteration=r['iteration'])
            filt = search.build_metadata_filter(r['entities']) if r['entities'] else None
            hits = [search.search_documents(ViTokenizer.tokenize(q), filter=filt) for q in r['queries']]
            pool = fusion.reciprocal_rank_fusion(hits)
            receipt = {'source': label, 'iteration': r['iteration'], 'query': r['query'], 'queries': r['queries'],
                       'grader_score': r['grader_score'], 'pool_count': len(pool), 'pool_sha256': digest(pool)}
            if label == 'sonnet_on':
                actual = json.loads((folder / 'rerank_receipts' / f"round_{r['iteration']}.json").read_text(encoding='utf-8'))
                assert receipt['pool_sha256'] == actual['input_sha256'], 'Historical pool digest mismatch'
                assert r['query'] == actual['query']
                receipt['historical_full_pool_digest_matches'] = True
            else:
                projected = fusion.rerank_documents_finetune(r['query'], pool)
                assert digest(projected) == digest(r['recorded_top5']), 'RRF top5 replay mismatch'
                receipt['historical_rrf_top5_matches'] = True
                receipt['historical_full_pool_digest_matches'] = None
            candidates = [{'rrf_rank': i+1, 'rrf_score': info['score'], 'content': content,
                           'metadata': info['doc_metadata']} for i, (content, info) in enumerate(pool)]
            receipt['recorded_top5_ids'] = [identifier(info['doc_metadata']) for _, info in r['recorded_top5']]
            receipt['candidates'] = candidates
            pools.append(receipt)
            atomic_json(OUT / f"{label}_round{r['iteration']}_pool.json", receipt)
    # GPT queries/candidate contents were frozen by the earlier diagnosis.
    for iteration in [1, 2]:
        old = json.loads((GPT / f'round{iteration}.json').read_text(encoding='utf-8'))
        pools.append({'source': 'gpt62_off', 'iteration': iteration, 'query': old['queries'][0]['query'],
                      'queries': [q['query'] for q in old['queries']], 'grader_score': [.30, .25][iteration-1],
                      'pool_count': old['native_rrf_top50_count'],
                      'candidates': old['candidates'][:old['native_rrf_top50_count']],
                      'historical_rrf_top5_matches': old['top5_exact_match_checkpoint'],
                      'crossencoder_is_counterfactual': True})
    del search, fusion, embedding, hits, pool
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    phase('loading_native_cpu_crossencoder')
    model = RerankModelFinetune(settings).model
    assert str(model.model.device) == 'cpu'
    all_targets = []
    for r in pools:
        phase('scoring_fixed_pool', source=r['source'], iteration=r['iteration'])
        docs = r['candidates']
        pairs = [(r['query'], clean(d['content'])) for d in docs]
        started = time.perf_counter()
        scores = [float(x) for x in model.predict(pairs)]  # Native default batch, activation and length.
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        ranks = {i: n+1 for n, i in enumerate(order)}
        for i, d in enumerate(docs):
            d.update(cross_score=scores[i], cross_rank=ranks[i], targets=target(d['metadata']))
        if r['source'] == 'sonnet_on':
            assert [identifier(docs[i]['metadata']) for i in order[:5]] == r['recorded_top5_ids'], 'Native CrossEncoder top5 replay mismatch'
            r['historical_cross_top5_matches'] = True
            actual = json.loads((SONNET_ON / 'rerank_receipts' / f"round_{r['iteration']}.json").read_text(encoding='utf-8'))
            r['historical_top5_max_score_delta'] = max(abs(scores[i] - actual['output'][n][1]['score']) for n, i in enumerate(order[:5]))
        r['cross_top5'] = [{k: docs[i][k] for k in ['metadata', 'cross_score', 'rrf_rank', 'targets']} for i in order[:5]]
        r['cross_seconds'] = time.perf_counter() - started
        r['target_ranks'] = []
        for key, (docno, article, description) in TARGETS.items():
            found = [{'rrf_rank': d['rrf_rank'], 'cross_rank': d['cross_rank'], 'cross_score': d['cross_score'],
                      'chunk_id': identifier(d['metadata']), 'source_excerpt': clean(d['content'])[:220]}
                     for d in docs if key in d['targets']]
            entry = {'source': r['source'], 'iteration': r['iteration'], 'target': key,
                     'document': docno, 'article': article, 'description': description, 'chunks': found}
            r['target_ranks'].append(entry)
            all_targets.append(entry)
        atomic_json(OUT / f"{r['source']}_round{r['iteration']}_scored.json", r)
    after = {name: file_hash(ROOT / name) for name in before}
    assert before == after, 'Protected input files changed'
    atomic_json(OUT / 'target_ranks.json', all_targets)
    atomic_json(OUT / 'validation.json', {'protected_unchanged': True, 'llm_api_calls': 0,
        'production_source_unchanged': True, 'index_read_only': True, 'crossencoder_device': str(model.model.device),
        'crossencoder_dtype': str(next(model.model.parameters()).dtype), 'torch_cpu_threads': torch.get_num_threads(),
        'default_batch_size_unchanged': True, 'new_training': False,
        'sonnet_on_both_pools_full_digest_matches': all(r.get('historical_full_pool_digest_matches') for r in pools if r['source']=='sonnet_on'),
        'sonnet_on_both_cross_top5_matches': all(r.get('historical_cross_top5_matches') for r in pools if r['source']=='sonnet_on')})
    lines = ['# Câu 10 — cùng query và pool: RRF so với CrossEncoder', '',
             'Không gọi LLM. Mỗi cặp trước/sau dùng nguyên một query và một pool. Query và pool giữa các lượt Sonnet/GPT khác nhau.', '',
             '| Lượt | Vòng | Nguồn | Hạng RRF | Hạng CrossEncoder |', '|---|---:|---|---|---|']
    for e in all_targets:
        a = ', '.join(str(d['rrf_rank']) for d in e['chunks']) or 'Không trong pool'
        b = ', '.join(str(d['cross_rank']) for d in e['chunks']) or '—'
        lines.append(f"| {e['source']} | {e['iteration']} | {e['document']} Điều {e['article']} | {a} | {b} |")
    lines += ['', 'Sonnet_on: pool tái lập khớp hash đầy đủ và top5 CrossEncoder khớp lượt chạy thực. Sonnet_off: top5 RRF khớp checkpoint; pool đầy đủ là tái lập. GPT6.2 dùng dữ liệu query/pool đã lưu của lần chạy lại câu10/11; CrossEncoder là phép thử offline, không phải System GPT đã bật rerank.', '',
              'Nguồn được chọn theo các ý của câu hỏi/đáp án tham chiếu và corpus; đây không phải rà soát hiệu lực pháp luật. Một điều luật có thể có nhiều chunk. Ngoài pool không đồng nghĩa không có trong index. Không suy diễn thứ hạng thành xác suất đúng pháp lý.']
    atomic_bytes(OUT / 'REPORT.md', '\n'.join(lines).encode('utf-8'))
    atomic_json(OUT / 'summary.json', {'question': 10, 'pool_count': len(pools), 'targets': all_targets,
                'gpt_comparison_run': str(GPT.relative_to(ROOT)), 'llm_api_calls': 0})
    phase('completed', pools_scored=len(pools))


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        phase('failed', exception_class=type(exc).__name__)
        raise

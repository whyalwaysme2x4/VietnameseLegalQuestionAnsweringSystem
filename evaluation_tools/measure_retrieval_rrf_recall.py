"""Measure RRF recall on 200 saved Sonnet queries without any external API.

Native functions are executed up to RRF, using signature-verified cached LLM
expansions. Completed historical checkpoints/reports remain read-only. This is
a supplementary retrieval measurement, not recovery of the original RRF pools.
"""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import inspect
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import time
from types import SimpleNamespace, MethodType
import urllib.request
import __future__

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RUN = ROOT / 'runs/sonnet55_retrieval_rrf_recall_20261214'
OLD = ROOT / 'runs/sonnet55_original_full_20261213/retrieval'
DATA = ROOT / 'source_research/Eval_Retrieval/retrieval_eval_dataset.json'
DB = OLD / 'checkpoints/retrieval.sqlite3'
CACHE = Path.home() / '.cache/legalqa-original-gpt-eval'
NETWORK = {'external_attempts_blocked': 0}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def guard_network():
    original = socket.socket.connect
    original_ex = socket.socket.connect_ex

    def allowed(sock, address):
        if sock.family not in (socket.AF_INET, socket.AF_INET6):
            return
        if address[0] not in ('127.0.0.1', 'localhost', '::1') or address[1] != 6333:
            NETWORK['external_attempts_blocked'] += 1
            raise RuntimeError('External network disabled for API-free recall measurement')

    def connect(sock, address):
        allowed(sock, address)
        return original(sock, address)

    def connect_ex(sock, address):
        allowed(sock, address)
        return original_ex(sock, address)

    socket.socket.connect, socket.socket.connect_ex = connect, connect_ex


def extract(path, name, namespace, cls=None):
    """Compile the original function unchanged, avoiding heavy unused imports."""
    tree = ast.parse(path.read_text(encoding='utf-8'))
    scope = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls).body if cls else tree.body
    node = next(n for n in scope if isinstance(n, ast.FunctionDef) and n.name == name)
    original_text = subprocess.run(['git', 'show', f'HEAD:{path.relative_to(ROOT).as_posix()}'],
                                   capture_output=True, check=True).stdout.decode('utf-8')
    old_tree = ast.parse(original_text)
    old_scope = next(n for n in old_tree.body if isinstance(n, ast.ClassDef) and n.name == cls).body if cls else old_tree.body
    old = next(n for n in old_scope if isinstance(n, ast.FunctionDef) and n.name == name)
    # The transport adapter is intentionally different; its signature is used
    # only for cached-request matching, never its network-executing body.
    if name != '_make_model':
        assert ast.dump(node, include_attributes=False) == ast.dump(old, include_attributes=False), name
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec',
                 flags=__future__.annotations.compiler_flag), namespace)
    return namespace[name]


def audit():
    import yaml
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.messages import convert_to_openai_messages
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables import RunnableLambda

    rows = json.loads(DATA.read_text(encoding='utf-8'))
    with sqlite3.connect(DB.resolve().as_uri() + '?mode=ro', uri=True) as conn:
        assert conn.execute('PRAGMA quick_check').fetchone()[0] == 'ok'
        identity = json.loads(conn.execute('SELECT value FROM meta WHERE key=?', ('identity',)).fetchone()[0])
        assert sha(DATA) == identity['dataset']
        calls = {sample: (sig, response) for sample, sig, response in conn.execute(
            'SELECT sample,signature,response FROM calls WHERE ordinal=0 AND active=1')}
        completed = {sample: json.loads(value) for sample, value in conn.execute(
            'SELECT key,value FROM samples WHERE completed=1')}
        step_counts = conn.execute('SELECT name,count(*) FROM steps WHERE active=1 GROUP BY name').fetchall()
        assert step_counts == [('retrieval_top5', 200)]
    assert len(rows) == len(completed) == len(calls) == 200
    shared = ROOT / 'source/function/utils_shared.py'
    ns = {'__file__': str(shared), 'os': os, 'yaml': yaml, 'ChatPromptTemplate': ChatPromptTemplate,
          'StrOutputParser': StrOutputParser}
    extract(shared, 'load_prompt_from_yaml', ns)
    extract(shared, 'clean_generated_queries', ns)
    generate = ROOT / 'source/generate/generate.py'
    native_query = extract(generate, 'generate_query', ns, 'Gemini_Generate')
    sig = inspect.signature(extract(generate, '_make_model', ns, 'Gemini_Generate'))
    settings = identity['pipeline']['settings']
    yaml_path = ROOT / 'source/core' / settings['YAML_PATH']
    assert sha(yaml_path) == identity['pipeline']['files'][yaml_path.relative_to(ROOT).as_posix()]
    verified = []
    for i, row in enumerate(rows):
        key = f'{i:06d}:{digest(row)}'
        assert key in completed and key in calls
        assert all(completed[key][k] == row[k] for k in ('id', 'query', 'domain', 'has_entities', 'gold_sohieu', 'gold_article'))
        request_sig, response = calls[key]
        assert isinstance(response, str) and response.strip()
        generator = SimpleNamespace(yaml_path=SimpleNamespace(YAML_PATH=settings['YAML_PATH']))
        seen = []

        def model_factory(*args, **kwargs):
            bound = sig.bind(generator, *args, **kwargs)
            bound.apply_defaults()
            parameters = {k: v for k, v in bound.arguments.items() if k != 'self'}

            def invoke(prompt):
                request = digest({'parameters': parameters, 'messages': convert_to_openai_messages(prompt)})
                assert request == request_sig, f'Expansion request mismatch: {row["id"]}'
                seen.append(request)
                return response
            return RunnableLambda(invoke)

        generator._make_model = model_factory
        queries = native_query(generator, row['query'])
        assert len(seen) == 1 and queries[0] == row['query']
        verified.append({'key': key, 'row': row, 'queries': queries,
                         'expansion_request_signature': request_sig,
                         'expansion_response_sha256': hashlib.sha256(response.encode('utf-8')).hexdigest()})
    return identity, verified


def index_snapshot():
    def request(path, body=None):
        req = urllib.request.Request('http://127.0.0.1:6333' + path,
            data=canonical(body).encode() if body is not None else None,
            headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)['result']
    info = request('/collections/Domain_Law')
    vector = info['config']['params']['vectors']['']
    assert info['status'] == 'green' and info['points_count'] == 11477
    assert vector['size'] == 768 and vector['distance'] == 'Cosine'
    hashes, payloads, offset = {}, {}, None
    while True:
        body = {'limit': 128, 'with_payload': True, 'with_vector': True}
        if offset is not None:
            body['offset'] = offset
        result = request('/collections/Domain_Law/points/scroll', body)
        for point in result['points']:
            ident = str(point['id'])
            payloads[ident] = digest(point['payload'])
            hashes[ident] = digest({'payload': point['payload'], 'vector': point['vector']})
        offset = result.get('next_page_offset')
        if offset is None:
            break
    assert len(hashes) == 11477
    return {'collection': 'Domain_Law', 'n_points': len(hashes), 'dimension': 768,
            'distance': 'Cosine', 'full_point_vector_payload_digest': digest(hashes),
            'payload_digests': payloads}


def run(audit_only=False):
    RUN.mkdir(parents=True, exist_ok=True)
    os.environ.update(HF_HUB_CACHE=str(CACHE / 'hf_hub'), HF_MODULES_CACHE=str(CACHE / 'hf_modules'),
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                      HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
    guard_network()
    write(RUN / 'status.json', {'state': 'auditing_cached_queries', 'completed': 0, 'total': 200,
                               'api_calls': 0, 'pid': os.getpid()})
    identity, cases = audit()
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in (DATA, DB, OLD / 'retrieval_judge_predictions.json', OLD / 'retrieval_judge_report.json')}
    settings = identity['pipeline']['settings']
    embedding_repo = settings['MODEL_EMBEDDING']
    marker = 'HF_HUB_CACHE/models--' + embedding_repo.replace('/', '--') + '/'
    model_files = {name: expected for name, expected in identity['pipeline']['model_files'].items()
                   if name.startswith(marker) and '/.no_exist/' not in name}
    for name, expected in model_files.items():
        path = CACHE / 'hf_hub' / name.split('HF_HUB_CACHE/', 1)[1]
        assert path.is_file() and sha(path) == expected, path.name
    for path, expected in identity['pipeline']['files'].items():
        if path.startswith('dataset/') and 'handled_semantic_Chunk_content_' in path:
            assert sha(ROOT / path) == expected
    write(RUN / 'cache_audit.json', {'verified_expansions': 200, 'source_files_sha256': hashes,
          'native_query_signature_matches': True, 'embedding_files_verified': len(model_files),
          'api_calls': 0, 'external_attempts_blocked': NETWORK['external_attempts_blocked']})
    write(RUN / 'queries_frozen.json', cases)
    print('Verified 200/200 cached expansion request signatures; no API calls.', flush=True)
    if audit_only:
        write(RUN / 'status.json', {'state': 'audit_passed', 'completed': 0, 'total': 200, 'api_calls': 0})
        return
    write(RUN / 'status.json', {'state': 'checking_index', 'completed': 0, 'total': 200, 'api_calls': 0})
    before_index = index_snapshot()
    historical = ROOT / 'runs/eval_system_v2_20261213/qdrant_payloads.json'
    old_points = json.loads(historical.read_text(encoding='utf-8'))
    old_payloads = {str(p['id']): digest(p['payload']) for p in old_points}
    del old_points
    assert old_payloads == before_index['payload_digests'], 'Index payloads differ from historical snapshot'
    del old_payloads
    run_identity = {'dataset': sha(DATA), 'cached_expansions': digest(cases),
                    'index': before_index['full_point_vector_payload_digest'],
                    'embedding_model_files': model_files, 'metadata_filter': identity['pipeline']['options']['retrieval_filter'],
                    'measurement': 'supplementary_rrf_recall_single_gold_article_v1'}
    identity_file = RUN / 'identity.json'
    if identity_file.exists():
        assert json.loads(identity_file.read_text(encoding='utf-8')) == run_identity, 'Resume identity mismatch'
    else:
        write(identity_file, run_identity)
    write(RUN / 'index_before.json', {k: v for k, v in before_index.items() if k != 'payload_digests'})
    del before_index['payload_digests']
    print('Index 11477 points verified against historical payloads. Loading embedding only.', flush=True)
    write(RUN / 'status.json', {'state': 'loading_embedding', 'completed': 0, 'total': 200, 'api_calls': 0})
    import torch
    torch.set_num_threads(4)
    from source.core.config import Settings
    from source.model.embedding_model import Sentences_Transformer_Embedding
    from source.data.vectordb.qdrant import Qdrant_Vector
    from source.search.utils_search import Qdrant_Utils
    from pyvi import ViTokenizer
    config = Settings()
    # Reuse the historical public checkpoint alias and device; the private
    # mirrors are byte-identical but do not replace historical experiment IDs.
    for key in ('MODEL_EMBEDDING', 'DEVICE', 'URL_QDRANT_LOCAL', 'EXIST_COLLECTION_NAME', 'YAML_PATH'):
        setattr(config, key, settings[key])
    config.URL_QDRANT_LOCAL = 'http://127.0.0.1:6333/'
    embedding = Sentences_Transformer_Embedding(config)
    store = Qdrant_Vector(config, embedding)
    connection = store.Open_Qdrant()
    # Connection reuse avoids repeatedly probing the dimension; the same native
    # search/filter function and 25-result per-query settings remain in force.
    store.Open_Qdrant = lambda: connection
    qutils = Qdrant_Utils(store)
    ns = {}
    rrf = extract(ROOT / 'source/rerank/utils_rerank.py', 'reciprocal_rank_fusion', ns, 'Rerank_Utils')
    retrieval = extract(ROOT / 'source_research/Eval_Retrieval/eval_retrieval_llm_judge.py', '_retrieve_top5', ns)
    start = time.perf_counter()
    results = []
    for i, case in enumerate(cases):
        row, key = case['row'], case['key']
        path = RUN / 'cases' / f'{i+1:03d}.json'
        if path.exists():
            saved = json.loads(path.read_text(encoding='utf-8'))
            assert saved['key'] == key and saved['identity'] == digest(run_identity)
            results.append(saved)
            continue
        pool = []

        def capture(nested):
            pool[:] = rrf(None, nested)
            return pool

        collector = SimpleNamespace(reciprocal_rank_fusion=capture,
                                    rerank_documents_finetune=lambda query, docs: [])
        generator = SimpleNamespace(generate_query=lambda query: case['queries'])
        tick = time.perf_counter()
        retrieval(generator, qutils, collector, row['query'], row.get('entities'),
                  identity['pipeline']['options']['retrieval_filter'])
        gold = (str(row['gold_sohieu']), str(row['gold_article']))
        ranks = [rank for rank, (_, data) in enumerate(pool, 1)
                 if (str(data['doc_metadata'].get('SoHieu', '')),
                     str(data['doc_metadata'].get('Article', ''))) == gold]
        saved = {'position': i+1, 'key': key, 'id': row['id'], 'domain': row['domain'],
                 'has_entities': row['has_entities'], 'identity': digest(run_identity),
                 'gold_sohieu': gold[0], 'gold_article': gold[1],
                 'gold_ranks': ranks, 'pool_size': len(pool), 'queries_count': len(case['queries']),
                 'recall': {str(k): int(any(rank <= k for rank in ranks)) for k in (10, 20, 50)},
                 'elapsed_seconds': time.perf_counter() - tick, 'rrf_pool': pool}
        write(path, saved)
        results.append(saved)
        write(RUN / 'status.json', {'state': 'retrieving', 'completed': len(results), 'total': 200,
              'api_calls': 0, 'elapsed_seconds': time.perf_counter() - start,
              'last_position': i+1, 'pid': os.getpid()})
        if len(results) % 10 == 0:
            print(f'RRF recall: {len(results)}/200 saved; elapsed {time.perf_counter()-start:.1f}s', flush=True)
    after_index = index_snapshot()
    assert before_index['full_point_vector_payload_digest'] == after_index['full_point_vector_payload_digest']
    assert hashes == {path: sha(ROOT / path) for path in hashes}
    assert NETWORK['external_attempts_blocked'] == 0

    def summarize(group):
        return {'n': len(group), **{f'recall@{k}': sum(r['recall'][str(k)] for r in group)/len(group)
                                   for k in (10, 20, 50)},
                'hits': {str(k): sum(r['recall'][str(k)] for r in group) for k in (10, 20, 50)}}
    report = {'overall': summarize(results),
              'by_domain': {d: summarize([r for r in results if r['domain'] == d])
                            for d in sorted({r['domain'] for r in results})},
              'by_has_entities': {str(flag): summarize([r for r in results if r['has_entities'] == flag])
                                  for flag in (True, False)},
              'measurement': 'supplementary_rrf_recall_single_gold_article_v1',
              'protocol': 'Gold is one (SoHieu, Article) per question; success if any chunk with the exact pair appears within k.',
              'expansions_replayed_from_original_run': 200, 'llm_api_calls': 0,
              'embedding_device': settings['DEVICE'], 'native_rrf_and_search': True,
              'reranker_bert_generator_judge_executed': False,
              'historical_index_payloads_match': True, 'index_vectors_payloads_unchanged_during_measurement': True,
              'not_recovery_of_original_rrf_pools': True,
              'elapsed_retrieval_seconds': sum(r['elapsed_seconds'] for r in results),
              'external_network_attempts': 0, 'source_reports_checkpoints_unchanged': True}
    write(RUN / 'report.json', report)
    write(RUN / 'status.json', {'state': 'completed', 'completed': 200, 'total': 200, 'api_calls': 0,
                               'overall': report['overall']})
    print(json.dumps(report['overall'], ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--audit-only', action='store_true')
    args = ap.parse_args()
    try:
        run(args.audit_only)
    except Exception as exc:
        # Errors are recorded by type only; do not leak configuration secrets.
        print(f'RRF recall stopped: {type(exc).__name__}', file=sys.stderr, flush=True)
        write(RUN / 'failure.json', {'type': type(exc).__name__, 'api_calls': 0,
                                    'external_attempts_blocked': NETWORK['external_attempts_blocked']})
        raise

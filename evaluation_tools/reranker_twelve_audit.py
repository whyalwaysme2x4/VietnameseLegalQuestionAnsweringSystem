"""Static and tokenizer-only audit; never runs training or LLM/model inference."""
from pathlib import Path
import collections
import gzip
import hashlib
import inspect
import json
import math
import os
import re
import sys
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation_tools.checkpoint_runtime import atomic_json, file_hash

OUT = ROOT / 'runs/reranker_twelve_checks_20261213'
SNAP = Path.home() / '.cache/legalqa-original-gpt-eval/hf_hub/models--minhquang24--rerank_model/snapshots/879807ae25ae6113ed74f21f4dc30a081ce7a399'


def normalize(text):
    return ' '.join(unicodedata.normalize('NFC', text).replace('_', ' ').casefold().split())


def key(text):
    return hashlib.sha256(normalize(text).encode('utf-8')).hexdigest()


def phase(state, **extra):
    atomic_json(OUT / 'status.json', {'state': state, 'pid': os.getpid(), 'updated_unix': time.time(), **extra})


def main():
    OUT.mkdir(exist_ok=True)
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    phase('checking_runtime_and_protected_inputs')
    protected = [ROOT / name for name in [
        'source/model/rerank_model_finetune.py', 'source/rerank/utils_rerank.py',
        'source/agent/orchestrator.py', 'source/core/gemini_prompting.yaml',
        'source_research/Source_Fine-Tuning/fine-tune-reranker.ipynb',
        'source_research/Source_Fine-Tuning/evaluation-rerankmodel.ipynb']]
    protected += [SNAP / name for name in ['model.safetensors', 'tokenizer.json', 'tokenizer_config.json', 'config.json', 'special_tokens_map.json']]
    before = {str(p): file_hash(p) for p in protected}
    atomic_json(OUT / 'protected_before.json', before)
    from transformers import AutoTokenizer
    from sentence_transformers import CrossEncoder
    tokenizer = AutoTokenizer.from_pretrained(str(SNAP), local_files_only=True, trust_remote_code=True)
    runtime = json.loads((ROOT / 'runs/reranker_four_groups_20261213/runtime.json').read_text(encoding='utf-8'))
    assert before[str(SNAP / 'model.safetensors')] == runtime['weights_sha256']
    tokenizer_hashes = {}
    for name in ['tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json']:
        p = ROOT / 'rerank_model' / name
        tokenizer_hashes[name] = {'hf_snapshot_sha256': file_hash(SNAP / name),
            'repo_training_artifact_sha256': file_hash(p) if p.exists() else None,
            'same_bytes': p.exists() and file_hash(p) == file_hash(SNAP / name)}
    src = inspect.getsource(CrossEncoder.predict)
    assert 'self.eval()' in src or 'self.model.eval()' in src
    atomic_json(OUT / 'runtime_and_identity.json', {
        'snapshot': str(SNAP), 'revision': SNAP.name, 'weight_hash_matches_prior_live_probe': True,
        'tokenizer_files': tokenizer_hashes, 'runtime': runtime,
        'predict_calls_eval': True, 'predict_source_sha256': hashlib.sha256(src.encode()).hexdigest(),
        'runtime_limit': runtime['max_length'], 'training_limit': 512})
    # The six newest frozen pools have never had their inputs truncated here.
    length_checks = []
    for p in sorted((ROOT / 'runs/question10_fixed_pool_comparison_20261213').glob('*_scored.json')):
        r = json.loads(p.read_text(encoding='utf-8'))
        from evaluation_tools.question10_fixed_pool_rerank import clean
        lengths = [len(tokenizer(r['query'], clean(d['content']), truncation=False)['input_ids']) for d in r['candidates']]
        length_checks.append({'source': r['source'], 'iteration': r['iteration'], 'pairs': len(lengths),
            'min': min(lengths), 'max': max(lengths), 'over512': sum(x > 512 for x in lengths),
            'over_runtime_limit': sum(x > runtime['max_length'] for x in lengths),
            'targets': [{'targets': d['targets'], 'tokens': lengths[i], 'rrf_rank': d['rrf_rank'], 'cross_rank': d['cross_rank']}
                        for i, d in enumerate(r['candidates']) if d['targets']]})
    atomic_json(OUT / 'latest_pool_lengths.json', length_checks)
    phase('auditing_full_training_dataset')
    dataset = OUT / 'training_source_law_vi.jsonl.gz'
    counts = collections.Counter()
    query_counts = collections.Counter()
    positive_pairs, negative_pairs = set(), set()
    positive_examples, negative_examples = {}, {}
    pos_neg_identical = []
    lexical = []
    top_overlap = []
    lengths = {'positive': [], 'hard_neg': []}
    batch = []
    def tokenize_batch():
        if not batch:
            return
        enc = tokenizer([q for q, _, _ in batch], [d for _, d, _ in batch],
                        truncation=False, padding=False, return_length=True,
                        return_attention_mask=False, return_token_type_ids=False)
        for (_, _, label), n in zip(batch, enc['length']):
            lengths[label].append(n)
        batch.clear()
    with gzip.open(dataset, 'rt', encoding='utf-8') as stream:
        for n, line in enumerate(stream):
            r = json.loads(line)
            assert set(r) == {'query', 'positive', 'hard_neg'}
            assert all(isinstance(v, str) and v.strip() for v in r.values())
            q, pos, neg = r['query'], r['positive'], r['hard_neg']
            qk = key(q)
            query_counts[qk] += 1
            pk, nk = (qk, key(pos)), (qk, key(neg))
            positive_pairs.add(pk)
            negative_pairs.add(nk)
            positive_examples.setdefault(pk, n)
            negative_examples.setdefault(nk, n)
            if pk == nk:
                pos_neg_identical.append(n)
            counts['rows'] += 1
            for label, value in r.items():
                counts[label + '_has_pyvi_underscore'] += '_' in value
                counts[label + '_starts_article'] += bool(re.match(r'\s*Điều\s+\d+', value))
            qt = set(normalize(q).split())
            nt = set(normalize(neg).split())
            pt = set(normalize(pos).split())
            overlap_neg = len(qt & nt) / len(qt) if qt else 0
            overlap_pos = len(qt & pt) / len(qt) if qt else 0
            lexical.append(overlap_neg)
            top_overlap.append((overlap_neg, n))
            batch.extend([(q, pos, 'positive'), (q, neg, 'hard_neg')])
            if len(batch) >= 32:
                tokenize_batch()
            if (n+1) % 2000 == 0:
                phase('auditing_full_training_dataset', rows=n+1)
    tokenize_batch()
    conflicts = sorted(positive_pairs & negative_pairs)
    conflict_examples = [{'positive_row': positive_examples[p], 'negative_row': negative_examples[p]}
                         for p in conflicts[:30]]
    def distribution(values):
        values = sorted(values)
        return {'n': len(values), 'min': values[0], 'median': values[len(values)//2],
                'p95': values[int(.95*(len(values)-1))], 'max': values[-1],
                'over512': sum(x > 512 for x in values), 'over8192': sum(x > 8192 for x in values)}
    summary = {'dataset': 'anti-ai/ViNLI-Zalo-supervised',
        'revision': 'e41cae3e519898fcd16a3798696ffb990fe498cd',
        'download_sha256': file_hash(dataset), 'counts': dict(counts),
        'unique_normalized_queries': len(query_counts), 'repeated_query_rows': sum(x-1 for x in query_counts.values()),
        'unique_positive_pairs': len(positive_pairs), 'unique_negative_pairs': len(negative_pairs),
        'same_row_positive_equals_negative': len(pos_neg_identical), 'same_row_examples': pos_neg_identical[:30],
        'same_query_document_has_both_labels_count': len(conflicts), 'conflict_examples': conflict_examples,
        'negative_query_word_coverage_mean': sum(lexical)/len(lexical),
        'negative_query_word_coverage_below_025': sum(v < .25 for v in lexical),
        'negative_query_word_coverage_above_075': sum(v > .75 for v in lexical),
        'lexical_coverage_not_semantic_hardness_or_ground_truth': True,
        'pair_token_lengths': {k: distribution(v) for k, v in lengths.items()},
        'historical_split_not_reconstructable': 'random.shuffle(samples) has no pinned Python seed; no exact sample-to-split manifest',
        'split_mechanism': 'two records per source query; row-level 90/10 then 90/10, not query-group split',
        'two_independent_rows_approximate_split_separation_probability': 1-(.81**2+.09**2+.10**2),
        'separation_probability_is_design_risk_not_measured_historical_leakage': True}
    atomic_json(OUT / 'training_data_audit.json', summary)
    # Save only selected examples needed for review, without corpus mutation.
    selected = set(pos_neg_identical[:10])
    for item in conflict_examples[:10]:
        selected.update([item['positive_row'], item['negative_row']])
    selected.update(n for _, n in sorted(top_overlap, reverse=True)[:8])
    examples = []
    with gzip.open(dataset, 'rt', encoding='utf-8') as stream:
        for n, line in enumerate(stream):
            if n in selected:
                examples.append({'row': n, **json.loads(line)})
    atomic_json(OUT / 'label_review_examples.json', examples)
    state = json.loads((ROOT / 'rerank_model/trainer_state.json').read_text(encoding='utf-8'))
    atomic_json(OUT / 'training_logs_review.json', {
        'best_metric': state['best_metric'], 'best_model_checkpoint': state['best_model_checkpoint'],
        'epoch': state['epoch'], 'global_step': state['global_step'],
        'eval_history': [x for x in state['log_history'] if 'eval_loss' in x],
        'artifact_not_proof_of_uploaded_weights_training_lineage': True,
        'overfitting_not_established_by_decreasing_validation_loss': True})
    assert before == {str(p): file_hash(p) for p in protected}
    atomic_json(OUT / 'validation.json', {'protected_unchanged': True, 'llm_api_calls': 0,
        'model_inference_calls': 0, 'training_calls': 0, 'tokenizer_only': True, 'source_core_changed': False,
        'dataset_audited_rows': counts['rows'], 'historical_author_environment_not_available': True})
    phase('completed', rows=counts['rows'])


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        phase('failed', exception_class=type(exc).__name__)
        raise

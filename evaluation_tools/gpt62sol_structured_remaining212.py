"""Continue original System positions 11..222, preserving the completed first10."""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import sys
import threading
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation_tools.original20_rerank_ab import audit, configure, module_for, scope_for
from evaluation_tools.checkpoint_runtime import RunLock, atomic_json, atomic_bytes, digest, file_hash, lineage
from evaluation_tools.parallel_runtime import NetworkGate, backup_checkpoints, dispatch
from evaluation_tools.system_runtime import SharedSystemPipeline, SystemExecution, SystemStore
from evaluation_tools.gpt62sol_generator_structured10 import RESPONSE_FORMAT, generator_structured_output

RUN = ROOT / 'runs/gpt62sol_structured_remaining212_20261213'
FIRST10 = ROOT / 'runs/gpt62sol_generator_structured_first10_20261213'
FIRST, LAST = 11, 222
COUNT = LAST - FIRST + 1


def prepared_scope():
    rows, scope = scope_for()
    keys = [f'{i:06d}:{digest(row)}' for i, row in enumerate(rows)]
    scope.update(first=FIRST, last=LAST, count=COUNT, keys=keys[FIRST-1:LAST],
                 benchmark='original_system_11_222_gpt62sol_generator_structured_rrf_only')
    assert len(scope['keys']) == 212 and len(set(scope['keys'])) == 212
    assert scope['keys'][0] == keys[10] and scope['keys'][-1] == keys[221]
    bundle = json.loads((FIRST10 / 'completed_bundle.json').read_text(encoding='utf-8'))
    assert bundle['partition']['keys'] == keys[:10]
    assert [sample['key'] for sample in bundle['samples']] == keys[:10]
    assert not set(scope['keys']) & set(bundle['partition']['keys'])
    assert bundle['partition']['dataset_sha256'] == scope['dataset_sha256']
    assert json.loads((FIRST10 / 'status.json').read_text(encoding='utf-8'))['state'] == 'completed'
    with (FIRST10 / 'predictions.csv').open(encoding='utf-8', newline='') as stream:
        scored = list(csv.DictReader(stream))
    assert len(scored) == 10
    for source, sample, result in zip(rows, bundle['samples'], scored):
        assert all(source[k] == result[k] for k in ('domain', 'question', 'answer'))
        assert sample['record']['system_answer'] == result['system_answer']
        assert all(k in result for k in ('cosine', 'rouge_l', 'token_f1'))
    return rows, scope, bundle


def checked_identity(settings, bundle):
    identity = lineage(ROOT, ROOT / 'runs/gpt6sol_20261211', settings)
    baseline = bundle['pipeline_identity']
    for name in ('files', 'model_files', 'settings', 'options', 'python', 'packages', 'git_index_manifest_sha256'):
        assert identity.get(name) == baseline.get(name), f'First10 configuration mismatch: {name}'
    protocol = baseline['pilot_protocol']
    assert protocol['generator_only_response_format'] == RESPONSE_FORMAT
    assert protocol['workers'] == 1 and protocol['reranker'] is False
    assert protocol['thinking_and_generation_budgets'] == 'native_unchanged'
    return identity


def merge_scored_results(dataset, scope):
    """Aggregate already native-scored, disjoint rows; never generate again."""
    blocks = []
    for folder, start, stop in ((FIRST10, 0, 10), (RUN, 10, 222)):
        with (folder / 'predictions.csv').open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == stop - start
        for original, result in zip(dataset[start:stop], rows):
            assert all(original[k] == result[k] for k in ('domain', 'question', 'answer'))
        blocks.extend(rows)
    assert len(blocks) == 222
    def average(rows):
        return {'n': len(rows), **{name: sum(float(row[name]) for row in rows)/len(rows)
            for name in ('cosine', 'rouge_l', 'token_f1')}}
    report = {'n_total': 222, 'n_scored': 222, 'overall': average(blocks),
        'by_domain': {domain: average([r for r in blocks if r['domain'] == domain])
                      for domain in sorted({r['domain'] for r in blocks})},
        'metric_policy': 'Aggregation of unmodified native per-row metrics; original Token-F1',
        'original_dataset_positions': [1, 222], 'new_api_calls_for_merge': 0}
    output = RUN / 'combined_first222'
    output.mkdir(exist_ok=True)
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(blocks[0]))
    writer.writeheader()
    writer.writerows(blocks)
    atomic_bytes(output / 'predictions.csv', stream.getvalue().encode('utf-8'))
    atomic_json(output / 'report.json', report)
    atomic_json(output / 'provenance.json', {
        'first10': str(FIRST10.relative_to(ROOT)), 'remaining212': str(RUN.relative_to(ROOT)),
        'input_predictions_sha256': [file_hash(p / 'predictions.csv') for p in (FIRST10, RUN)],
        'dataset_sha256': scope['dataset_sha256'], 'no_overlap_or_missing_positions': True})
    return report


def main(preflight=False):
    RUN.mkdir(parents=True, exist_ok=True)
    configure(RUN)
    from source.core.config import Settings
    from source.generate.generate import Gemini_Generate
    settings = Settings()
    assert settings.LLM_PROVIDER == 'openai' and settings.OPENAI_API_KEY
    assert settings.OPENAI_BASE_URL.rstrip('/') == 'https://api.shopaikey.com/v1'
    assert settings.OPENAI_MODEL == 'gpt-6.2-sol'
    source_audit = audit()
    dataset, scope, previous = prepared_scope()
    identity = checked_identity(settings, previous)
    if preflight:
        print(json.dumps({'preflight': 'ok', 'positions': [FIRST, LAST], 'count': COUNT,
            'first10_preserved': True, 'same_source_prompts_models_settings': True,
            'same_generator_schema': True, 'api_calls': 0}))
        return
    sys.path.insert(0, str(ROOT / 'runs/gpt6sol_20261211'))
    from run_parallel_evals import ensure_qdrant
    from observe_api_metadata import observe_api_metadata
    (RUN / 'checkpoints').mkdir(exist_ok=True)
    identity['continuation_protocol'] = {
        'runner_sha256': file_hash(Path(__file__)), 'scope': scope,
        'structured_helper_sha256': file_hash(ROOT / 'evaluation_tools/gpt62sol_generator_structured10.py'),
        'workers': 1, 'reranker': False, 'selection': 'original_RRF_top5',
        'thinking_and_generation_budgets': 'native_unchanged',
        'generator_only_response_format': RESPONSE_FORMAT,
        'metrics': 'unmodified_native_cosine_rouge_l_original_token_f1',
        'memory_guard_skipped_by_existing_user_authorization': True,
        'first10_bundle_sha256': file_hash(FIRST10 / 'completed_bundle.json'),
        'invalid_generator_schema_action': 'pause_incomplete_no_auto_retry_no_parser_repair'}
    with contextlib.ExitStack() as stack:
        for name in ('parallel_coordinator', 'planner', 'retrieval', 'system'):
            stack.enter_context(RunLock(ROOT / 'runs/gpt6sol_20261211/checkpoints' / (name + '.lock')))
        stack.enter_context(RunLock(RUN / 'coordinator.lock'))
        ensure_qdrant()
        atomic_json(RUN / 'scope.json', scope)
        atomic_json(RUN / 'source_audit.json', source_audit)
        module = module_for('without_rerank', RUN)
        store = SystemStore(RUN / 'checkpoints/system_part1.sqlite3',
            {'pipeline': identity, 'stage': 'system', 'dataset': file_hash(module.DATASET)}, scope)
        gate = NetworkGate(RUN / 'checkpoints/api_dispatch.sqlite3', target=32, ceiling=35, initial=1, maximum=1)
        engine = SystemExecution(RUN, 'system', module, identity, store=store, scope=scope,
            gate=gate, export_lock=threading.RLock(), stop_on_quota=True)
        def status(state, **extra):
            completed = len(store.records())
            atomic_json(RUN / 'status.json', {'state': state, 'pid': os.getpid(),
                'updated_utc': datetime.now(timezone.utc).isoformat(),
                'completed': completed, 'total': COUNT, 'first': FIRST, 'last': LAST,
                'previously_completed': 10, 'overall_completed': 10 + completed, 'overall_total': 222,
                'model': settings.OPENAI_MODEL, 'reranker': False, 'workers': 1,
                'generator_structured_outputs': True, 'api_gate': gate.snapshot(), **extra})
        try:
            backup_checkpoints(RUN, 'before_continuation')
            engine.guard_pause()
            missing = [i for i in range(FIRST-1, LAST) if engine.keys[i] not in store.records()]
            if missing:
                status('loading_pipeline')
                base = module._build_orchestrator()
                pipeline = SharedSystemPipeline(base)
                module._build_orchestrator = pipeline.clone
                module._make_embedder = lambda: base.embedding
                with dispatch(Gemini_Generate, gate):
                    for i in missing:
                        status('running', current_question=i+1)
                        started = time.perf_counter()
                        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                        with observe_api_metadata(RUN / 'observations' / f'question_{i+1}' / stamp), generator_structured_output(RUN, settings):
                            engine.predict(Gemini_Generate, indices=[i])
                        record = store.records().get(engine.keys[i])
                        atomic_json(RUN / 'timings' / f'question_{i+1}.json', {
                            'question_number': i+1, 'completed': record is not None,
                            'wall_seconds': time.perf_counter()-started, 'native_record': record,
                            'resumed_partial_samples': store.get('partial_replay_samples', [])})
                        status('running', last_completed=i+1)
                        if record is None or gate.halted.is_set():
                            status('paused_or_incomplete')
                            return
            status('scoring')
            report = engine.score_part()
            engine.bundle()
            combined = merge_scored_results(dataset, scope)
            atomic_json(RUN / 'summary.json', {'model': settings.OPENAI_MODEL, 'count': COUNT,
                'original_dataset_positions': [FIRST, LAST], 'reranker': False,
                'thinking': 'default', 'workers': 1, 'generator_structured_outputs': True,
                'report': report, 'combined_first222_report': combined})
            status('completed')
            print('Completed positions11..222; native metrics and combined222 saved.', flush=True)
        except BaseException as exc:
            status('interrupted', exception_class=type(exc).__name__)
            raise
        finally:
            try:
                engine.export()
                snapshot = backup_checkpoints(RUN, 'continuation_exit')
                atomic_json(RUN / 'checkpoint_exit_receipt.json', {'snapshot_folder': str(snapshot)})
            finally:
                store.close()
                gate.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    main(parser.parse_args().preflight)

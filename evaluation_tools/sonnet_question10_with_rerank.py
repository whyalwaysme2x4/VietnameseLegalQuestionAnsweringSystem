"""Fresh native CrossEncoder System run for original dataset question 10 only."""
import contextlib
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation_tools.original20_rerank_ab import audit, configure, module_for, scope_for
from evaluation_tools.checkpoint_runtime import RunLock, atomic_json, atomic_bytes, file_hash, lineage, digest
from evaluation_tools.parallel_runtime import NetworkGate, dispatch, backup_checkpoints
from evaluation_tools.system_runtime import SystemStore, SystemExecution, SharedSystemPipeline
from evaluation_tools.api_connection_retry import ConnectionRetry
from evaluation_tools.sonnet_generator_compat import generator_output
from evaluation_tools.claude55_refusal10 import selected_scope, provider_error

RUN = ROOT / 'runs/claude_sonnet55_question10_with_rerank_20261213'
BASELINE = ROOT / 'runs/claude_sonnet55_compat_refusal10_20261213/cases/question_10'


def compare():
    def row(path):
        with path.open(encoding='utf-8', newline='') as f:
            result = list(csv.DictReader(f))
        assert len(result) == 1
        return result[0]
    before, after = row(BASELINE / 'predictions.csv'), row(RUN / 'predictions.csv')
    assert all(before[k] == after[k] for k in ['question', 'answer', 'domain'])
    keys = ['cosine', 'rouge_l', 'token_f1']
    result = {'position': 10, 'model': 'claude-sonnet-5-5', 'without_rerank': before, 'with_rerank': after,
              'delta_with_minus_without': {k: float(after[k]) - float(before[k]) for k in keys},
              'limits': 'One selected question; new LLM outputs may change queries/pools. Baseline uses partial replay and startup cooldown; latency is not a pure reranker comparison.'}
    atomic_json(RUN / 'comparison.json', result)
    lines = ['# Câu 10 — Sonnet, bật rerank', '', '| Metric | Tắt rerank | Bật rerank |', '|---|---:|---:|']
    for k in keys:
        lines.append(f'| {k} | {float(before[k]):.4f} | {float(after[k]):.4f} |')
    lines += ['', '## Câu hỏi', '', after['question'], '', '## Đáp án mới', '', after['system_answer'], '', result['limits']]
    atomic_bytes(RUN / 'COMPARISON.md', '\n'.join(lines).encode('utf-8'))


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    configure(RUN)
    from source.core.config import Settings
    from source.generate.generate import Gemini_Generate
    from source.rerank.utils_rerank import Rerank_Utils, RRFOnly_Utils
    settings = Settings()
    assert settings.LLM_PROVIDER == 'openai' and settings.OPENAI_MODEL == 'claude-sonnet-5-5'
    assert settings.OPENAI_BASE_URL.rstrip('/') == 'https://api.shopaikey.com/v1' and settings.OPENAI_API_KEY
    atomic_json(RUN / 'source_audit.json', audit())
    sys.path.insert(0, str(ROOT / 'runs/gpt6sol_20261211'))
    from run_parallel_evals import ensure_qdrant
    from observe_api_metadata import observe_api_metadata
    with contextlib.ExitStack() as stack:
        for name in ['parallel_coordinator', 'planner', 'retrieval', 'system']:
            stack.enter_context(RunLock(ROOT / 'runs/gpt6sol_20261211/checkpoints' / (name + '.lock')))
        stack.enter_context(RunLock(RUN / 'coordinator.lock'))
        ensure_qdrant()
        identity = lineage(ROOT, ROOT / 'runs/gpt6sol_20261211', settings)
        prior = json.loads((BASELINE / 'completed_bundle.json').read_text(encoding='utf-8'))['pipeline_identity']
        for field in ['files', 'model_files', 'settings', 'options', 'python', 'packages', 'git_index_manifest_sha256']:
            assert identity.get(field) == prior.get(field), field
        identity['experiment'] = {'question_position': 10, 'reranker': True, 'fresh_full_pipeline': True,
            'generator_schema': 'same strict format and whole-code-fence compatibility as baseline',
            'runner_sha256': file_hash(Path(__file__)),
            'adapter_sha256': file_hash(ROOT / 'evaluation_tools/sonnet_generator_compat.py')}
        module = module_for('with_rerank', RUN)
        rows, _ = scope_for()
        scope = selected_scope(rows, 10)
        scope['benchmark'] = 'original_system_sonnet_question10_with_native_rerank'
        store = SystemStore(RUN / 'checkpoints/system_part1.sqlite3',
            {'pipeline': identity, 'stage': 'system', 'dataset': file_hash(module.DATASET)}, scope)
        stack.callback(store.close)
        gate = NetworkGate(RUN / 'checkpoints/api_dispatch.sqlite3', target=32, ceiling=35, initial=1, maximum=1)
        stack.callback(gate.close)
        engine = SystemExecution(RUN, 'system', module, identity, store=store, scope=scope, gate=gate,
                                 export_lock=threading.RLock(), stop_on_quota=True)

        def status(state, **extra):
            atomic_json(RUN / 'status.json', {'state': state, 'pid': os.getpid(), 'model': settings.OPENAI_MODEL,
                'positions': [10], 'total': 1, 'completed': len(store.records()), 'reranker': True,
                'generator_schema': True, 'updated_utc': datetime.now(timezone.utc).isoformat(),
                'api_gate': gate.snapshot(), **extra})
        try:
            status('loading_pipeline')
            base = module._build_orchestrator()
            assert type(base.rerank_utils) is Rerank_Utils and not isinstance(base.rerank_utils, RRFOnly_Utils)
            assert base.rerank_utils.model_finetune is not None
            original = base.rerank_utils.rerank_documents_finetune
            round_number = 0

            def traced(query, documents):
                nonlocal round_number
                result = original(query, documents)
                round_number += 1
                atomic_json(RUN / 'rerank_receipts' / f'round_{round_number}.json', {
                    'query': query, 'input_count': len(documents), 'input_sha256': digest(documents),
                    'output_count': len(result), 'output': result,
                    'crossencoder_class': type(base.rerank_utils.model_finetune).__name__,
                    'native_wrapper': 'Rerank_Utils', 'reranker_model': settings.RERANK})
                return result
            base.rerank_utils.rerank_documents_finetune = traced
            pipeline = SharedSystemPipeline(base)
            module._build_orchestrator = pipeline.clone
            module._make_embedder = lambda: base.embedding
            if not store.records():
                status('running', current_question=10)
                stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                with dispatch(Gemini_Generate, gate, retry_policy=ConnectionRetry(RUN)), \
                     observe_api_metadata(RUN / 'observations' / stamp), generator_output(RUN, settings):
                    engine.predict(Gemini_Generate, indices=[9])
            if not store.records() or gate.halted.is_set():
                status('paused_or_incomplete', current_question=10)
                return
            status('scoring')
            engine.score_part()
            engine.bundle()
            compare()
            status('completed')
        except BaseException as exc:
            status('interrupted', **provider_error(exc))
            raise
        finally:
            engine.export()
            backup_checkpoints(RUN, 'exit')


if __name__ == '__main__':
    main()

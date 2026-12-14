"""GPT6.2Sol low-thinking first3 experiment; other requests/pipeline unchanged."""
from __future__ import annotations

import contextlib
import csv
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
from evaluation_tools.checkpoint_runtime import RunLock, atomic_json, file_hash, lineage, digest
from evaluation_tools.parallel_runtime import NetworkGate, backup_checkpoints, dispatch, ACTIVE
from evaluation_tools.system_runtime import SharedSystemPipeline, SystemExecution, SystemStore

RUN = ROOT / 'runs/gpt62sol_low_first3_20261213'


@contextlib.contextmanager
def low_reasoning(run):
    """Add precisely one transport field; restore the original caller on exit."""
    import httpx
    original=httpx.post

    def post(*args, **kwargs):
        execution=ACTIVE.get()
        assert execution is not None and execution.current is not None
        assert args and str(args[0]) == 'https://api.shopaikey.com/v1/chat/completions'
        body=kwargs.get('json')
        assert isinstance(body,dict) and body.get('model')=='gpt-6.2-sol'
        assert 'reasoning_effort' not in body and 'thinking' not in body
        modified={**body,'reasoning_effort':'low'}
        assert {k:v for k,v in modified.items() if k!='reasoning_effort'}==body
        atomic_json(run/'reasoning_policy_receipts'/f'{execution.current[:6]}_call{execution.ordinal-1:02d}.json', {
            'sample_key':execution.current,'ordinal':execution.ordinal-1,
            'reasoning_effort':'low','only_added_field':'reasoning_effort',
            'original_body_sha256':digest(body),'sent_body_sha256':digest(modified),
            'original_prompt_and_sampling_and_budgets_preserved':True})
        return original(*args,**{**kwargs,'json':modified})

    httpx.post=post
    try:
        yield
    finally:
        httpx.post=original


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / 'checkpoints').mkdir(exist_ok=True)
    configure(RUN)
    sys.path.insert(0, str(ROOT / 'runs/gpt6sol_20261211'))
    from run_parallel_evals import ensure_qdrant
    from observe_api_metadata import observe_api_metadata
    os.environ['DB_PATH'] = str(RUN / 'system_chat_history.db')
    from source.core.config import Settings
    from source.generate.generate import Gemini_Generate
    settings = Settings()
    assert settings.LLM_PROVIDER == 'openai'
    assert settings.OPENAI_BASE_URL.rstrip('/') == 'https://api.shopaikey.com/v1'
    assert settings.OPENAI_MODEL == 'gpt-6.2-sol' and settings.OPENAI_API_KEY
    atomic_json(RUN / 'source_audit.json', audit())
    _, scope = scope_for()
    scope.update(last=3, count=3, keys=scope['keys'][:3],
                 benchmark='original_system_first3_gpt62sol_low_shopaikey_rrf_only')
    atomic_json(RUN / 'scope.json', scope)
    with contextlib.ExitStack() as stack:
        for name in ['parallel_coordinator', 'planner', 'retrieval', 'system']:
            stack.enter_context(RunLock(ROOT / 'runs/gpt6sol_20261211/checkpoints' / (name + '.lock')))
        stack.enter_context(RunLock(RUN / 'coordinator.lock'))
        ensure_qdrant()
        identity = lineage(ROOT, ROOT / 'runs/gpt6sol_20261211', settings)
        identity['pilot_protocol'] = {
            'runner_sha256': file_hash(Path(__file__)), 'scope': scope,
            'workers': 1, 'reranker': False, 'selection': 'original_RRF_top5',
            'memory_guard_skipped_by_existing_user_authorization': True,
            'metrics': 'unmodified_native_cosine_rouge_l_original_token_f1',
            'thinking': {'reasoning_effort':'low','scope':'all_LLM_requests'},
            'generation_budgets': 'native_unchanged',
            'provider': 'ShopAIKey', 'fresh_outputs_not_reused_from_other_runs': True,
        }
        module = module_for('without_rerank', RUN)
        store = SystemStore(RUN / 'checkpoints/system_part1.sqlite3',
                            {'pipeline': identity, 'stage': 'system',
                             'dataset': file_hash(module.DATASET)}, scope)
        gate = NetworkGate(RUN / 'checkpoints/api_dispatch.sqlite3',
                           target=32, ceiling=35, initial=1, maximum=1)
        engine = SystemExecution(RUN, 'system', module, identity, store=store,
                                 scope=scope, gate=gate, export_lock=threading.RLock(),
                                 stop_on_quota=True)

        def status(state, **extra):
            atomic_json(RUN / 'status.json', {
                'state': state, 'pid': os.getpid(),
                'updated_utc': datetime.now(timezone.utc).isoformat(),
                'completed': len(store.records()), 'total': 3,
                'model': settings.OPENAI_MODEL, 'reranker': False,
                'reasoning_effort': 'low',
                'api_gate': gate.snapshot(), **extra})

        try:
            backup_checkpoints(RUN, 'before_first5')
            missing = [i for i, key in enumerate(scope['keys']) if key not in store.records()]
            if missing:
                status('loading_pipeline')
                base = module._build_orchestrator()
                pipeline = SharedSystemPipeline(base)
                module._build_orchestrator = pipeline.clone
                module._make_embedder = lambda: base.embedding
                with dispatch(Gemini_Generate, gate):
                    for i in missing:
                        status('running', current_question=i + 1)
                        started = time.perf_counter()
                        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                        with observe_api_metadata(RUN / 'observations' / f'question_{i+1}' / stamp), low_reasoning(RUN):
                            engine.predict(Gemini_Generate, indices=[i])
                        record = store.records().get(scope['keys'][i])
                        atomic_json(RUN / 'timings' / f'question_{i+1}.json', {
                            'question_number': i + 1, 'completed': record is not None,
                            'wall_seconds': time.perf_counter() - started,
                            'native_record': record,
                            'resumed_partial_samples': store.get('partial_replay_samples', [])})
                        status('running', last_completed=i + 1)
                        if record is None or gate.halted.is_set():
                            status('paused_or_incomplete')
                            return
            status('scoring')
            report = engine.score_part()
            engine.bundle()
            with module.CACHE.open(encoding='utf-8', newline='') as stream:
                rows = list(csv.DictReader(stream))
            atomic_json(RUN / 'summary.json', {
                'model': settings.OPENAI_MODEL, 'reranker': False, 'count': len(rows),
                'original_dataset_positions': [1, 2, 3],
                'reasoning_effort': 'low',
                'report': report, 'rows': rows,
                'latency_note': 'Native pipeline latency excludes model loading and offline metric scoring; sequential worker.'})
            status('completed')
            print('Completed all3 low-reasoning questions; native metrics saved.', flush=True)
        except BaseException as exc:
            status('interrupted', exception_class=type(exc).__name__)
            raise
        finally:
            try:
                engine.export()
                receipts = backup_checkpoints(RUN, 'first5_exit')
                atomic_json(RUN / 'checkpoint_exit_receipt.json', {'snapshot_folder': str(receipts)})
            finally:
                store.close()
                gate.close()


if __name__ == '__main__':
    main()
    if json.loads((RUN / 'status.json').read_text(encoding='utf-8'))['state'] == 'completed':
        from evaluation_tools.compare_gpt62sol_low3 import main as summarize
        summarize()

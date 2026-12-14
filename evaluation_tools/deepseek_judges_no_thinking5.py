"""Original System first5: disable thinking for Grader/Checker requests only.

Experiment-only transport override; no source agent/prompt/metric modification.
"""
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
from evaluation_tools.checkpoint_runtime import RunLock, atomic_json, file_hash, lineage
from evaluation_tools.parallel_runtime import NetworkGate, backup_checkpoints, dispatch
from evaluation_tools.system_runtime import SharedSystemPipeline, SystemExecution, SystemStore

RUN = ROOT / 'runs/deepseek_pro_judges_no_thinking5_20261213'


@contextlib.contextmanager
def judge_thinking_override():
    import httpx
    from langchain_core.prompts import ChatPromptTemplate
    from source.agent.grader import SYSTEM_PROMPT as GRADER_PROMPT
    from source.agent.hallucination_checker import SYSTEM_PROMPT as CHECKER_PROMPT
    expected = {ChatPromptTemplate.from_messages([('system', prompt)]).format_messages()[0].content: budget
                for prompt, budget in [(GRADER_PROMPT, 500), (CHECKER_PROMPT, 600)]}
    original = httpx.post

    def post(*args, **kwargs):
        body = kwargs.get('json')
        if isinstance(body, dict):
            messages = body.get('messages') or []
            first = messages[0] if messages else {}
            content = first.get('content')
            budget = expected.get(content) if first.get('role') == 'system' and isinstance(content, str) else None
            if budget is not None:
                assert body.get('model') == 'deepseek-v4-pro'
                assert body.get('max_tokens') == budget
                assert 'thinking' not in body and 'reasoning_effort' not in body
                kwargs = dict(kwargs, json={**body, 'thinking': {'type': 'disabled'}})
        return original(*args, **kwargs)

    httpx.post = post
    try:
        yield
    finally:
        httpx.post = original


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
    assert settings.OPENAI_BASE_URL.rstrip('/') == 'https://api.deepseek.com'
    assert settings.OPENAI_MODEL == 'deepseek-v4-pro' and settings.OPENAI_API_KEY
    atomic_json(RUN / 'source_audit.json', audit())
    _, scope = scope_for()
    scope.update(last=5, count=5, keys=scope['keys'][:5],
                 benchmark='original_system_first5_deepseek_pro_rrf_only_judges_no_thinking')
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
            'thinking_override': {'grader': 'disabled', 'checker': 'disabled', 'others': 'native_default'},
            'generation_budgets': 'native_unchanged',
            'override_scope': 'exact_native_rendered_system_prompt_and_expected_budget',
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
                'completed': len(store.records()), 'total': 5,
                'model': settings.OPENAI_MODEL, 'reranker': False,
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
                        # Override runs before the observer, which therefore sees
                        # the actual outgoing payload including the thinking toggle.
                        with observe_api_metadata(RUN / 'observations' / f'question_{i+1}' / stamp), judge_thinking_override():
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
                'original_dataset_positions': [1, 2, 3, 4, 5],
                'report': report, 'rows': rows,
                'latency_note': 'Native pipeline latency excludes model loading and offline metric scoring; sequential worker.'})
            status('completed')
            print('Completed all 5; native metrics saved.', flush=True)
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

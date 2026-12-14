"""Fresh original System positions10 and11; preserve official222 outputs."""
from __future__ import annotations

import contextlib
import copy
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

RUN = ROOT / 'runs/gpt62sol_rerun10_11_20261213T134736'

from evaluation_tools.gpt62sol_generator_structured10 import RESPONSE_FORMAT, generator_structured_output
from evaluation_tools.api_connection_retry import ConnectionRetry, DELAYS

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
    scope.update(first=10, last=11, count=2, keys=scope['keys'][9:11],
                 benchmark='original_system_fresh_rerun10_11_gpt62sol_generator_structured_rrf_only')
    assert scope['keys'] == scope_for()[1]['keys'][9:11] and len(scope['keys']) == 2
    atomic_json(RUN / 'scope.json', scope)
    with contextlib.ExitStack() as stack:
        for name in ['parallel_coordinator', 'planner', 'retrieval', 'system']:
            stack.enter_context(RunLock(ROOT / 'runs/gpt6sol_20261211/checkpoints' / (name + '.lock')))
        stack.enter_context(RunLock(RUN / 'coordinator.lock'))
        ensure_qdrant()
        identity = lineage(ROOT, ROOT / 'runs/gpt6sol_20261211', settings)
        previous = json.loads((ROOT/'runs/gpt62sol_generator_structured_first10_20261213/completed_bundle.json').read_text(encoding='utf-8'))['pipeline_identity']
        for name in ('files','model_files','settings','options','python','packages','git_index_manifest_sha256'):
            assert identity.get(name) == previous.get(name), f'Previous-run configuration mismatch: {name}'
        identity['pilot_protocol'] = {
            'runner_sha256': file_hash(Path(__file__)), 'scope': scope,
            'workers': 1, 'reranker': False, 'selection': 'original_RRF_top5',
            'memory_guard_skipped_by_existing_user_authorization': True,
            'metrics': 'unmodified_native_cosine_rouge_l_original_token_f1',
            'thinking_and_generation_budgets': 'native_unchanged',
            'generator_only_response_format': RESPONSE_FORMAT,
            'structured_schema_sha256': digest(RESPONSE_FORMAT),
            'invalid_generator_schema_action': 'pause_incomplete_no_auto_retry_no_parser_repair',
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
                'completed': len(store.records()), 'total': 2,
                'model': settings.OPENAI_MODEL, 'reranker': False,
                'generator_structured_outputs': True,
                'api_gate': gate.snapshot(), **extra})

        try:
            backup_checkpoints(RUN, 'before_rerun10_11')
            missing = [i for i in range(scope['first']-1, scope['last']) if engine.keys[i] not in store.records()]
            if missing:
                status('loading_pipeline')
                base = module._build_orchestrator()
                pipeline = SharedSystemPipeline(base)
                module._build_orchestrator = pipeline.clone
                module._make_embedder = lambda: base.embedding
                with dispatch(Gemini_Generate, gate, retry_policy=ConnectionRetry(RUN)):
                    for i in missing:
                        status('running', current_question=i + 1)
                        started = time.perf_counter()
                        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                        with observe_api_metadata(RUN / 'observations' / f'question_{i+1}' / stamp), generator_structured_output(RUN, settings):
                            engine.predict(Gemini_Generate, indices=[i])
                        record = store.records().get(engine.keys[i])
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
                'original_dataset_positions': [10, 11],
                'generator_structured_outputs': True,
                'report': report, 'rows': rows,
                'latency_note': 'Native pipeline latency excludes model loading and offline metric scoring; sequential worker.'})
            status('completed')
            print('Completed fresh positions10 and11; native metrics saved.', flush=True)
        except BaseException as exc:
            status('interrupted', exception_class=type(exc).__name__)
            raise
        finally:
            try:
                engine.export()
                receipts = backup_checkpoints(RUN, 'rerun10_11_exit')
                atomic_json(RUN / 'checkpoint_exit_receipt.json', {'snapshot_folder': str(receipts)})
            finally:
                store.close()
                gate.close()



def compare_results():
    previous = ROOT/'runs/gpt62sol_structured_remaining212_20261213/combined_first222'
    with (previous/'predictions.csv').open(encoding='utf-8',newline='') as f:
        old = list(csv.DictReader(f))[9:11]
    with (RUN/'predictions.csv').open(encoding='utf-8',newline='') as f:
        new = list(csv.DictReader(f))
    assert len(old) == len(new) == 2
    pairs = []
    for n,a,b in zip([10,11],old,new):
        assert all(a[k] == b[k] for k in ['domain','question','answer'])
        pairs.append({'position':n,'question':b['question'],'reference_answer':b['answer'],
            'old':{'answer':a['system_answer'],'seconds':float(a['latency_ms'])/1000,'citations':int(a['n_references']),**{k:float(a[k]) for k in ['cosine','rouge_l','token_f1']}},
            'new':{'answer':b['system_answer'],'seconds':float(b['latency_ms'])/1000,'citations':int(b['n_references']),**{k:float(b[k]) for k in ['cosine','rouge_l','token_f1']}}})
    atomic_json(RUN/'comparison.json',{'positions':[10,11],'pairs':pairs,
        'fresh_model_outputs':True,'official222_not_overwritten':True,
        'old_predictions_sha256':file_hash(previous/'predictions.csv'),
        'note':'Same configured model, prompts, metrics, corpus/index and RRF-only pipeline; generated rewrites/contexts may differ. First question includes startup gate cooldown; resume includes cache overhead.'})
    lines=['# Chạy lại câu10 và11','', '| Câu | Giây cũ | Giây mới | Cosine cũ | Cosine mới | ROUGE-L mới | Token-F1 gốc mới | Nguồn mới |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for p in pairs:
        a,b=p['old'],p['new']
        lines.append(f"| {p['position']} | {a['seconds']:.3f} | {b['seconds']:.3f} | {a['cosine']:.4f} | {b['cosine']:.4f} | {b['rouge_l']:.4f} | {b['token_f1']:.4f} | {b['citations']} |")
    for p in pairs:
        lines += ['',f"## Câu {p['position']}",'',p['question'],'','**Đáp án mới:**',p['new']['answer'],'','**Đáp án cũ:**',p['old']['answer']]
    (RUN/'COMPARISON.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__ == '__main__':
    main()
    if json.loads((RUN/'status.json').read_text(encoding='utf-8'))['state'] == 'completed':
        compare_results()

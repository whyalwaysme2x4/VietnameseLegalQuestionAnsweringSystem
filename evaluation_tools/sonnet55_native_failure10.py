"""Ten GPT6.2 refusal cases, fresh Sonnet native System with CrossEncoder."""
import argparse
import contextlib
import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation_tools import sonnet55_original_full as suite
from evaluation_tools.checkpoint_runtime import RunLock, atomic_json, atomic_bytes, digest, file_hash, lineage
from evaluation_tools.parallel_runtime import NetworkGate, backup_checkpoints, dispatch
from evaluation_tools.system_runtime import SystemExecution, SystemStore, SharedSystemPipeline
from evaluation_tools.api_connection_retry import ConnectionRetry

RUN = ROOT / 'runs/sonnet55_native_failure10_20261214'
POSITIONS = [10, 11, 13, 26, 35, 37, 41, 42, 43, 44]
BASELINE = ROOT / 'runs/gpt62sol_structured_remaining212_20261213/combined_first222/predictions.csv'


def scope(rows, n):
    return {'schema': 1, 'part': 0, 'first': n, 'last': n, 'count': 1, 'full_total': 722,
        'dataset_sha256': file_hash(ROOT / suite.DATA['system']), 'keys': [f'{n-1:06d}:{digest(rows[n-1])}'],
        'benchmark': 'original_system_native_rerank_sonnet_selected_failure10'}


def merge(folders):
    with BASELINE.open(encoding='utf-8', newline='') as f:
        old = list(csv.DictReader(f))
    records, comparisons = [], []
    for n, folder in zip(POSITIONS, folders):
        with (folder / 'eval_system_predictions.csv').open(encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1
        row, previous = rows[0], old[n-1]
        assert all(row[k] == previous[k] for k in ['question', 'answer', 'domain'])
        records.append({'position': n, **row})
        comparisons.append({'position': n, 'gpt62_previous': previous, 'sonnet_native_rerank': row})
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(records[0]))
    writer.writeheader(); writer.writerows(records)
    atomic_bytes(RUN / 'predictions.csv', stream.getvalue().encode('utf-8'))
    def mean(rows): return {k: sum(float(r[k]) for r in rows)/len(rows) for k in ['cosine', 'rouge_l', 'token_f1']}
    report = {'n': 10, 'positions': POSITIONS, 'sonnet_native_rerank': mean(records),
              'gpt62_previous': mean([old[n-1] for n in POSITIONS]),
              'limits': 'Selected historical failures, not independent test set; prior GPT6.2 had no rerank and Generator schema, so this is not model-only ablation.'}
    atomic_json(RUN / 'comparison.json', {'report': report, 'samples': comparisons})
    atomic_json(RUN / 'report.json', report)
    text = ['# Sonnet 5.5 — 10 câu GPT6.2 từng từ chối', '',
            'CrossEncoder gốc bật; parser/prompt/metrics gốc, không Structured Outputs.', '',
            '| Câu | Cosine GPT6.2 cũ | Cosine Sonnet | ROUGE-L Sonnet | Token-F1 gốc | Giây | Nguồn |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for pair in comparisons:
        a, b = pair['gpt62_previous'], pair['sonnet_native_rerank']
        text.append(f"| {pair['position']} | {float(a['cosine']):.4f} | {float(b['cosine']):.4f} | {float(b['rouge_l']):.4f} | {float(b['token_f1']):.4f} | {float(b['latency_ms'])/1000:.2f} | {b['n_references']} |")
    text += ['', report['limits']]
    for pair in comparisons:
        text += ['', f"## Câu {pair['position']}", '', pair['sonnet_native_rerank']['question'], '', pair['sonnet_native_rerank']['system_answer']]
    atomic_bytes(RUN / 'RESULTS.md', '\n'.join(text).encode('utf-8'))


def worker():
    RUN.mkdir(parents=True, exist_ok=True)
    suite.configure(RUN)
    import torch
    torch.set_num_threads(1)
    from source.core.config import Settings
    from source.generate.generate import Gemini_Generate
    from source.rerank.utils_rerank import Rerank_Utils
    settings = Settings()
    assert settings.LLM_PROVIDER == 'openai' and settings.OPENAI_MODEL == 'claude-sonnet-5-5' and settings.OPENAI_API_KEY
    audit = suite.native_audit()
    atomic_json(RUN / 'source_audit.json', audit)
    with contextlib.ExitStack() as stack:
        # Full-suite coordinator must have exited its cooperative pause first.
        stack.enter_context(RunLock(suite.RUN / 'coordinator.lock'))
        for name in ['parallel_coordinator', 'planner', 'retrieval', 'system']:
            stack.enter_context(RunLock(ROOT / 'runs/gpt6sol_20261211/checkpoints' / (name + '.lock')))
        stack.enter_context(RunLock(RUN / 'coordinator.lock'))
        index = suite.ensure_index()
        identity = lineage(ROOT, ROOT / 'runs/gpt6sol_20261211', settings)
        identity['pilot'] = {'positions': POSITIONS, 'native_reranker': True, 'native_parser': True,
            'structured_outputs': False, 'fresh_outputs': True, 'cpu_threads': 1,
            'runner_sha256': file_hash(Path(__file__)), 'full_suite_paused': True}
        with (ROOT / suite.DATA['system']).open(encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 722
        (RUN / 'checkpoints').mkdir(exist_ok=True)
        gate = NetworkGate(RUN / 'checkpoints/api_dispatch.sqlite3', target=32, ceiling=35, initial=1, maximum=1)
        stack.callback(gate.close)
        engines, folders = [], []
        for n in POSITIONS:
            folder = RUN / 'cases' / f'question_{n}'
            folder.mkdir(parents=True, exist_ok=True)
            module = suite.module_for('system', folder)
            part = scope(rows, n)
            store = SystemStore(folder / 'checkpoints/system.sqlite3',
                {'pipeline': identity, 'stage': 'system', 'dataset': file_hash(module.DATASET)}, part)
            stack.callback(store.close)
            engines.append(SystemExecution(folder, 'system', module, identity, store=store, scope=part,
                gate=gate, export_lock=threading.RLock(), stop_on_quota=True))
            folders.append(folder)
        def status(state, **extra):
            atomic_json(RUN / 'status.json', {'state': state, 'pid': os.getpid(), 'model': settings.OPENAI_MODEL,
                'positions': POSITIONS, 'total': 10, 'completed': sum(len(e.store.records()) for e in engines),
                'reranker': True, 'native_parser': True, 'structured_outputs': False,
                'updated_utc': suite.now(), 'api_gate': gate.snapshot(), **extra})
        try:
            status('loading_pipeline')
            base = engines[0].module._build_orchestrator()
            assert type(base.rerank_utils) is Rerank_Utils
            pipeline = SharedSystemPipeline(base)
            for e in engines:
                e.module._build_orchestrator = pipeline.clone
                e.module._make_embedder = lambda: base.embedding
            with dispatch(Gemini_Generate, gate, retry_policy=ConnectionRetry(RUN)):
                for n, engine, folder in zip(POSITIONS, engines, folders):
                    if not engine.store.records():
                        status('running', current_question=n)
                        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                        with suite.api_observer(folder / 'observations' / stamp, settings):
                            engine.predict(Gemini_Generate, indices=[n-1])
                    if not engine.store.records() or gate.halted.is_set():
                        status('paused_or_incomplete', current_question=n)
                        return 75
                    engine.score_part(); engine.bundle()
                    backup_checkpoints(folder, 'case_completed')
                    status('running', last_completed=n)
            merge(folders)
            status('completed')
            return 0
        except BaseException as exc:
            status('interrupted', exception_class=type(exc).__name__)
            raise
        finally:
            for engine, folder in zip(engines, folders):
                engine.export(); backup_checkpoints(folder, 'exit')
            backup_checkpoints(RUN, 'exit')


def supervise():
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / 'runner.stdout.log').open('a', encoding='utf-8') as out, (RUN / 'runner.stderr.log').open('a', encoding='utf-8') as err:
        proc = subprocess.Popen([sys.executable, '-X', 'utf8', '-X', 'faulthandler', '-u', str(Path(__file__))],
            cwd=ROOT, stdout=out, stderr=err, env={**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'},
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        atomic_json(RUN / 'launcher.json', {'pid': proc.pid, 'started_utc': suite.now(), 'positions': POSITIONS,
            'count': 10, 'model': 'claude-sonnet-5-5', 'native_reranker': True, 'native_parser': True,
            'structured_outputs': False, 'automatic_restart': False})
        code = proc.wait()
        atomic_json(RUN / 'process_exit.json', {'pid': proc.pid, 'returncode': code,
            'exit_hex': hex(code & 0xffffffff), 'ended_utc': suite.now()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--supervise', action='store_true')
    args = parser.parse_args()
    if args.supervise:
        supervise()
    else:
        try:
            code = worker()
        except BaseException as exc:
            print('Stopped:', type(exc).__name__, flush=True)
            code = 75
        sys.exit(code)

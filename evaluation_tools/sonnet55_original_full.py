"""Original three benchmarks, fresh Sonnet-only outputs and durable resume."""
from __future__ import annotations

import argparse
import ast
import contextlib
import csv
import copy
from datetime import datetime, timezone
import gc
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation_tools.checkpoint_runtime import RunLock, atomic_json, digest, file_hash, lineage
from evaluation_tools.parallel_runtime import ConcurrentExecution, NetworkGate, shared_store, dispatch, backup_checkpoints, ACTIVE
from evaluation_tools.api_connection_retry import ConnectionRetry
from evaluation_tools.system_runtime import SystemExecution, SystemStore, SharedSystemPipeline

RUN = ROOT / 'runs/sonnet55_original_full_20261213'
COMMIT = '8c151b082635d17f74619dcea5e17b6bb0b0b4be'
STAGES = ('planner', 'retrieval', 'system')
COUNTS = {'planner': 1000, 'retrieval': 200, 'system': 722}
FILES = {
    'planner': 'source_research/Agentic_RAG/eval/eval_planner.py',
    'retrieval': 'source_research/Eval_Retrieval/eval_retrieval_llm_judge.py',
    'system': 'source_research/Eval_System/eval_system.py',
}
DATA = {
    'planner': 'source_research/Agentic_RAG/eval/planner_eval_dataset.json',
    'retrieval': 'source_research/Eval_Retrieval/retrieval_eval_dataset.json',
    'system': 'source_research/Eval_System/eval_system_dataset.csv',
}


def now():
    return datetime.now(timezone.utc).isoformat()


def original(name):
    return subprocess.check_output(['git', 'show', COMMIT + ':' + name], cwd=ROOT)


def native_audit():
    """Reject native changes outside the two API configuration/caller files."""
    names = subprocess.check_output(['git', 'ls-files', 'source'], cwd=ROOT, text=True).splitlines()
    names += list(FILES.values()) + list(DATA.values())
    allowed = {'source/core/config.py', 'source/generate/generate.py'}
    hashes = {}
    for name in names:
        p = ROOT / name
        if p.suffix not in {'.py', '.yaml', '.yml', '.json', '.csv'}:
            continue
        if name not in allowed:
            expected = original(name).replace(b'\r\n', b'\n')
            if name == FILES['retrieval']:
                before = b'_make_model(temperature=0.0, max_tokens=200)'
                assert expected.count(before) == 1
                expected = expected.replace(before, b'_make_model(temperature=0.0, max_tokens=512)')
            assert p.read_bytes().replace(b'\r\n', b'\n') == expected, name
        hashes[name] = file_hash(p)
    old = ast.parse(original('source/generate/generate.py').decode('utf-8'))
    new = ast.parse((ROOT / 'source/generate/generate.py').read_text(encoding='utf-8'))
    def methods(tree):
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Gemini_Generate')
        return {n.name: ast.dump(n) for n in cls.body if isinstance(n, ast.FunctionDef) and n.name != '_make_model'}
    assert methods(old) == methods(new), 'Generation primitives changed beyond API factory'
    return {'baseline_commit': COMMIT, 'native_files_identical_except_api_and_authorized_judge_budget': True,
            'authorized_exception': {'retrieval_judge_max_tokens': {'before': 200, 'after': 512}},
            'generator_primitives_ast_identical': True, 'file_hashes': hashes}


def upgrade_retrieval_checkpoint(path, new_identity):
    """Keep only pre-judge successes after the explicitly authorized budget change."""
    if not path.exists():
        return
    connection = sqlite3.connect(path)
    try:
        assert connection.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        metadata = {k: json.loads(v) for k, v in connection.execute('select key,value from meta')}
        old_identity = metadata['identity']
        if old_identity == new_identity:
            return
        manifest = json.loads((RUN / 'changes/retrieval_judge512/manifest.json').read_text(encoding='utf-8'))
        assert connection.execute('select count(*) from samples where completed=1').fetchone()[0] == 0
        assert all(ordinal == 0 for (ordinal,) in connection.execute('select ordinal from calls where active=1'))
        assert all(name == 'retrieval_top5' and start == 0 and end == 1
                   for name, start, end in connection.execute('select name,ordinal,end_ordinal from steps where active=1'))
        expected = copy.deepcopy(old_identity)
        pipeline = expected['pipeline']
        assert pipeline['settings']['OPENAI_MODEL'] == 'claude-sonnet-5-5'
        assert pipeline['files'][FILES['retrieval']] == manifest['before_sha256']['judge_before.py']
        assert pipeline['run_policy']['runner_sha256'] == manifest['before_sha256']['runner_before.py']
        pipeline['files'][FILES['retrieval']] = file_hash(ROOT / FILES['retrieval'])
        pipeline['run_policy']['runner_sha256'] = file_hash(Path(__file__))
        pipeline['run_policy']['retrieval_judge_max_tokens'] = 512
        assert expected == new_identity, 'Unrelated identity change: refusing checkpoint migration'
        receipt = {'old_identity_sha256': digest(old_identity), 'new_identity_sha256': digest(new_identity),
                   'change': 'only retrieval judge max_tokens 200->512 and corresponding runner audit',
                   'completed_judgments_reused': 0, 'pre_judge_calls_and_top5_preserved': True, 'updated_utc': now()}
        with connection:
            for key, value in [('identity', new_identity), ('identity_hash', digest(new_identity)),
                               ('authorized_budget_upgrade', receipt)]:
                connection.execute('insert or replace into meta(key,value) values (?,?)', (key, json.dumps(value, ensure_ascii=False, sort_keys=True)))
        atomic_json(path.parent / 'budget_upgrade_receipt.json', receipt)
    finally:
        connection.close()


def stage_completed(stage):
    """Skip an already scored Sonnet stage without migrating its provenance."""
    folder = RUN / stage
    path = folder / 'checkpoints' / (stage + '.sqlite3')
    if not path.exists() or not (folder / 'completion.json').exists():
        return False
    connection = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        metadata = {k: json.loads(v) for k, v in connection.execute('select key,value from meta')}
        if connection.execute('select count(*) from samples where completed=1').fetchone()[0] != COUNTS[stage]:
            return False
        assert metadata['identity']['pipeline']['settings']['OPENAI_MODEL'] == 'claude-sonnet-5-5'
        assert metadata['identity']['dataset'] == file_hash(ROOT / DATA[stage])
        module = module_for(stage, folder)
        cache = getattr(module, 'CACHE_PATH' if stage == 'planner' else 'CACHE')
        report = getattr(module, 'REPORT_PATH' if stage == 'planner' else 'REPORT')
        return (metadata.get('phase') in ('completed', 'part_completed') and
                file_hash(cache) == metadata.get('cache_sha256') and
                file_hash(report) == metadata.get('report_sha256'))
    finally:
        connection.close()


def configure(folder):
    cache = Path.home() / '.cache/legalqa-original-gpt-eval'
    os.environ['HF_HUB_CACHE'] = str(cache / 'hf_hub')
    os.environ['HF_MODULES_CACHE'] = str(cache / 'hf_modules')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['DB_PATH'] = str(folder / 'eval_chat_history.db')


def module_for(stage, folder):
    path = ROOT / FILES[stage]
    spec = importlib.util.spec_from_file_location('sonnet_original_' + stage + '_' + uuid.uuid4().hex, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if stage == 'planner':
        module.CACHE_PATH = folder / 'planner_eval_predictions.json'
        module.REPORT_PATH = folder / 'planner_eval_report.json'
    else:
        module.CACHE = folder / ('retrieval_judge_predictions.json' if stage == 'retrieval' else 'eval_system_predictions.csv')
        module.REPORT = folder / ('retrieval_judge_report.json' if stage == 'retrieval' else 'eval_system_report.json')
    return module


def ensure_index():
    subprocess.run(['docker', 'start', 'legalqa_original_gpt6sol_git_20261211'],
                   check=True, stdout=subprocess.DEVNULL, timeout=30)
    import time
    for attempt in range(30):
        try:
            with urllib.request.urlopen('http://127.0.0.1:6333/collections/Domain_Law', timeout=3) as response:
                result = json.load(response)['result']
            vector = result['config']['params']['vectors']['']
            assert result['points_count'] == 11477 and vector['size'] == 768 and vector['distance'] == 'Cosine'
            return {'collection': 'Domain_Law', 'points': 11477, 'dimension': 768, 'distance': 'Cosine'}
        except OSError:
            if attempt == 29:
                raise
            time.sleep(1)


@contextlib.contextmanager
def api_observer(folder, settings):
    """Observe only, assert original transport body without schema overrides."""
    import httpx
    original_post = httpx.post
    def post(*args, **kwargs):
        body = kwargs.get('json') or {}
        assert set(body) == {'model', 'messages', 'temperature', 'max_tokens', 'top_p', 'stream'}
        assert body['model'] == 'claude-sonnet-5-5'
        assert args and str(args[0]) == settings.OPENAI_BASE_URL.rstrip('/') + '/chat/completions'
        execution = ACTIVE.get()
        assert execution and execution.current
        response = original_post(*args, **kwargs)
        record = {'sample': execution.current, 'ordinal': execution.ordinal-1,
                  'http_status': response.status_code, 'requested_model': body['model'],
                  'no_schema_or_reasoning_override': True}
        if response.status_code < 400:
            try:
                choice = response.json()['choices'][0]
                content = choice['message'].get('content')
                record.update(finish_reason=choice.get('finish_reason'), content_type=type(content).__name__,
                              content_characters=len(content) if isinstance(content, str) else None)
            except (ValueError, KeyError, IndexError, TypeError):
                record['response_shape_invalid'] = True
        atomic_json(folder / 'api_receipts' / (uuid.uuid4().hex + '.json'), record)
        return response
    httpx.post = post
    try:
        yield
    finally:
        httpx.post = original_post


def stage_worker(stage):
    folder = RUN / stage
    folder.mkdir(parents=True, exist_ok=True)
    configure(folder)
    import torch
    torch.set_num_threads(1)
    from source.core.config import Settings
    from source.generate.generate import Gemini_Generate
    settings = Settings()
    assert settings.LLM_PROVIDER == 'openai' and settings.OPENAI_MODEL == 'claude-sonnet-5-5' and settings.OPENAI_API_KEY
    assert settings.OPENAI_BASE_URL.rstrip('/') == 'https://api.shopaikey.com/v1'
    audit = native_audit()
    atomic_json(folder / 'source_audit.json', audit)
    with contextlib.ExitStack() as stack:
        stack.enter_context(RunLock(folder / 'checkpoints/stage.lock'))
        index = ensure_index()
        identity = lineage(ROOT, ROOT / 'runs/gpt6sol_20261211', settings)
        identity['run_policy'] = {'id': RUN.name, 'model': settings.OPENAI_MODEL,
            'native_reranker': True, 'native_parser': True, 'structured_outputs': False,
            'native_metrics': True, 'old_outputs_imported': False, 'workers': 1,
            'cpu_threads': 1, 'runner_sha256': file_hash(Path(__file__)),
            'retrieval_judge_max_tokens': 512,
            'api_adapter_sha256': file_hash(ROOT / 'source/generate/openai_compat.py')}
        module = module_for(stage, folder)
        (RUN / 'checkpoints').mkdir(exist_ok=True)
        gate = NetworkGate(RUN / 'checkpoints/api_dispatch.sqlite3', target=32, ceiling=35, initial=1, maximum=1)
        stack.callback(gate.close)
        if stage == 'system':
            with (ROOT / DATA[stage]).open(encoding='utf-8', newline='') as f:
                rows = list(csv.DictReader(f))
            scope = {'schema': 1, 'part': 0, 'first': 1, 'last': 722, 'count': 722, 'full_total': 722,
                     'dataset_sha256': file_hash(ROOT / DATA[stage]),
                     'keys': [f'{i:06d}:{digest(row)}' for i, row in enumerate(rows)],
                     'benchmark': 'original_full_system_722_sonnet55_fresh'}
            store = SystemStore(folder / 'checkpoints/system.sqlite3',
                {'pipeline': identity, 'stage': stage, 'dataset': file_hash(ROOT / DATA[stage])}, scope)
            engine = SystemExecution(folder, stage, module, identity, store=store, scope=scope,
                gate=gate, export_lock=threading.RLock(), stop_on_quota=True)
        else:
            if stage == 'retrieval':
                upgrade_retrieval_checkpoint(folder / 'checkpoints/retrieval.sqlite3',
                    {'pipeline': identity, 'stage': stage, 'dataset': file_hash(ROOT / DATA[stage])})
            store = shared_store(folder, stage, module, identity)
            engine = ConcurrentExecution(folder, stage, module, identity, store=store,
                gate=gate, export_lock=threading.RLock(), stop_on_quota=True)
        stack.callback(store.close)
        assert len(engine.dataset) == COUNTS[stage]
        def status(state, **extra):
            atomic_json(folder / 'status.json', {'state': state, 'stage': stage, 'model': settings.OPENAI_MODEL,
                'pid': os.getpid(), 'completed': len(store.records()), 'total': COUNTS[stage],
                'reranker': stage != 'planner', 'native_parser': True, 'updated_utc': now(),
                'api_gate': gate.snapshot(), **extra})
        try:
            status('loading_pipeline')
            if stage == 'system' and len(store.records()) < COUNTS[stage]:
                base = module._build_orchestrator()
                from source.rerank.utils_rerank import Rerank_Utils
                assert type(base.rerank_utils) is Rerank_Utils
                pipeline = SharedSystemPipeline(base)
                module._build_orchestrator = pipeline.clone
                module._make_embedder = lambda: base.embedding
            status('running')
            with api_observer(folder, settings), dispatch(Gemini_Generate, gate, retry_policy=ConnectionRetry(folder)):
                engine.predict(Gemini_Generate)
            if len(store.records()) != COUNTS[stage] or gate.halted.is_set():
                status('paused_or_incomplete')
                return 75
            status('scoring')
            report = engine.score_part() if stage == 'system' else engine.score()
            if stage == 'system':
                engine.bundle()
            atomic_json(folder / 'completion.json', {'stage': stage, 'completed': COUNTS[stage],
                'model': settings.OPENAI_MODEL, 'pipeline_identity': identity, 'index': index,
                'report': report, 'finished_utc': now()})
            status('completed')
            return 0
        except BaseException as exc:
            status('interrupted', exception_class=type(exc).__name__)
            raise
        finally:
            engine.export()
            backup_checkpoints(folder, 'exit')
            backup_checkpoints(RUN, stage + '_exit')


def progress():
    result = {}
    for stage in STAGES:
        path = RUN / stage / 'checkpoints' / (stage + '.sqlite3')
        completed = 0
        if path.exists():
            c = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=5)
            try:
                completed = c.execute('select count(*) from samples where completed=1').fetchone()[0]
            finally:
                c.close()
        result[stage] = {'completed': completed, 'total': COUNTS[stage]}
    return result


def coordinator():
    RUN.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack:
        stack.enter_context(RunLock(RUN / 'coordinator.lock'))
        # Exclude old benchmark runners while this suite owns the model/index.
        for name in ['parallel_coordinator', 'planner', 'retrieval', 'system']:
            stack.enter_context(RunLock(ROOT / 'runs/gpt6sol_20261211/checkpoints' / (name + '.lock')))
        for stage in STAGES:
            if stage_completed(stage):
                continue
            folder = RUN / stage
            folder.mkdir(exist_ok=True)
            with (folder / 'runner.stdout.log').open('a', encoding='utf-8') as out, (folder / 'runner.stderr.log').open('a', encoding='utf-8') as err:
                env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
                proc = subprocess.Popen([sys.executable, '-X', 'utf8', '-X', 'faulthandler', '-u',
                    str(Path(__file__)), '--stage', stage], cwd=ROOT, stdout=out, stderr=err,
                    env=env, creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                while True:
                    atomic_json(RUN / 'status.json', {'state': 'running', 'active_stage': stage,
                        'pid': os.getpid(), 'worker_pid': proc.pid, 'model': 'claude-sonnet-5-5',
                        'updated_utc': now(), 'progress': progress(), 'reranker': True,
                        'native_parser': True, 'old_outputs_imported': False})
                    try:
                        code = proc.wait(timeout=15)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                atomic_json(folder / 'process_exit.json', {'pid': proc.pid, 'returncode': code,
                    'unsigned_hex': hex(code & 0xffffffff), 'ended_utc': now()})
            if code != 0:
                atomic_json(RUN / 'status.json', {'state': 'paused_or_failed', 'active_stage': stage,
                    'returncode': code, 'exit_hex': hex(code & 0xffffffff), 'progress': progress(),
                    'updated_utc': now(), 'automatic_restart': False})
                return
        atomic_json(RUN / 'status.json', {'state': 'completed', 'model': 'claude-sonnet-5-5',
            'progress': progress(), 'updated_utc': now(), 'old_outputs_imported': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=STAGES)
    args = parser.parse_args()
    if args.stage:
        try:
            code = stage_worker(args.stage)
        except BaseException as exc:
            # Do not print uncontrolled provider error strings or secrets.
            print('Stopped:', type(exc).__name__, flush=True)
            code = 75
        sys.exit(code)
    coordinator()

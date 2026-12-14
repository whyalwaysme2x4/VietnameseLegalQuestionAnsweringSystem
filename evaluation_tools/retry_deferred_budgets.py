"""Resume the two frozen deferred cohorts with explicitly authorized budgets.

Opt-in launcher only: existing source, runners and their fingerprints stay intact.
Legacy successful calls are replayed only when their full native request matches.
Fresh calls are signed with their effective budget, never with the old budget.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import inspect
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation_tools.checkpoint_runtime import RunLock, atomic_json, digest, file_hash, pause_reason
from evaluation_tools.output_limit_defer import DeferringSystemExecution

TASK = ROOT / 'runs/sonnet55_deferred_budget_retry_20261214'
BASE = ROOT / 'runs/sonnet55_laptop_part1_222_20261214'
UNION = ROOT / 'runs/sonnet55_union61_20261214'
BUDGETS = {500: 2048, 600: 4096}


def policy():
    return {'version': 1, 'launcher_sha256': file_hash(Path(__file__)),
            'grader_max_tokens': 2048, 'checker_max_tokens': 4096,
            'legacy_successful_calls_preserved': True,
            'scope': 'frozen deferred CrossEncoder30 and Union32 only',
            'other_budgets_prompts_sampling_pipeline_metrics_unchanged': True,
            'empty_response_222': 'one resume attempt; defer again if still empty, do not accept empty text'}


class BudgetExecution(DeferringSystemExecution):
    """Same graph; selective budget ceilings and exact legacy-cache replay."""

    @contextlib.contextmanager
    def observe_quota(self, ordinal):
        try:
            yield
        except Exception as exc:
            from source.generate.openai_compat import ModelResponseError
            # The previously manually deferred case222 is not an output-limit error.
            # Let other authorized retries finish if its provider still returns empty.
            empty_keys = self.store.get('deferred_budget_empty_keys', [])
            if (isinstance(exc, ModelResponseError) and exc.reason == 'missing_or_empty_content'
                    and self.current in empty_keys):
                self.had_error = True
                with self.deferred.lock:
                    value = {'sample_key': self.current, 'position': int(self.current.split(':')[0]) + 1,
                             'ordinal': ordinal, 'reason': exc.reason, 'status': 'deferred',
                             'source': 'authorized_resume_still_empty', 'updated_epoch': time.time()}
                    self.deferred.data['items'][self.current] = value
                    self.deferred.data['history'].append(value.copy())
                    atomic_json(self.deferred.path, self.deferred.data)
            else:
                # Reuse existing truncation deferral and quota/error handling.
                with super().observe_quota(ordinal):
                    raise
            raise

    def model_factory(self, original):
        from langchain_core.messages import HumanMessage, convert_to_openai_messages
        from langchain_core.runnables import RunnableLambda
        signature = inspect.signature(original)
        execution = self

        def factory(instance, *args, **kwargs):
            bound = signature.bind(instance, *args, **kwargs)
            bound.apply_defaults()
            native = {k: v for k, v in bound.arguments.items() if k != 'self'}
            effective = dict(native)
            targets = execution.store.get('deferred_budget_targets', [])
            if execution.current in targets:
                effective['max_tokens'] = BUDGETS.get(native['max_tokens'], native['max_tokens'])
            model = original(instance, **effective)

            def invoke(prompt, config=None):
                execution.guard_pause()
                if execution.current is None:
                    raise RuntimeError('Model call outside active sample')
                messages = prompt.to_messages() if hasattr(prompt, 'to_messages') else prompt
                if isinstance(messages, str):
                    messages = [HumanMessage(content=messages)]
                messages = convert_to_openai_messages(messages)
                native_hash = digest({'parameters': native, 'messages': messages})
                effective_hash = digest({'parameters': effective, 'messages': messages})
                ordinal = execution.ordinal
                execution.ordinal += 1
                # Peek before lookup: lookup with a new signature would invalidate
                # the remaining old chain even if a native successful call matches.
                with execution.store.lock:
                    row = execution.store.db.execute(
                        'select signature from calls where sample=? and ordinal=? and active=1 order by id desc limit 1',
                        (execution.current, ordinal)).fetchone()
                    chosen = native_hash if row and row[0] == native_hash else effective_hash
                    hit, value = execution.store.lookup(execution.current, ordinal, chosen)
                receipt = {'sample': execution.current, 'ordinal': ordinal,
                           'native_max_tokens': native['max_tokens'], 'effective_max_tokens': effective['max_tokens'],
                           'request_signature': chosen if hit else effective_hash,
                           'cached_native_budget': bool(hit and chosen == native_hash), 'replayed': hit,
                           'created_epoch': time.time()}
                path = execution.run / 'observations/budget_receipts' / (uuid.uuid4().hex + '.json')
                if hit:
                    execution.replayed += 1
                    execution.partial_replayed.add(execution.current)
                    with execution.store.db:
                        saved = set(execution.store.get('partial_replay_samples', []))
                        execution.store.put('partial_replay_samples', sorted(saved | {execution.current}))
                    atomic_json(path, {**receipt, 'state': 'replayed'})
                    return value
                start = time.perf_counter()
                atomic_json(path, {**receipt, 'state': 'dispatching'})
                try:
                    with execution.observe_quota(ordinal):
                        value = model.invoke(prompt, config=config)
                    if not isinstance(value, str):
                        raise TypeError('Checkpoint requires a text-returning API provider')
                except Exception as exc:
                    execution.had_error = True
                    execution.store.error(execution.current, ordinal, exc)
                    atomic_json(path, {**receipt, 'state': 'error', 'exception_class': type(exc).__name__,
                                       'reason': getattr(exc, 'reason', None)})
                    info = pause_reason(exc=exc)
                    if execution.stop_on_quota and info:
                        execution.pause(info, ordinal, record=False)
                    raise
                execution.store.response(execution.current, ordinal, effective_hash, value, time.perf_counter() - start)
                execution.fresh += 1
                atomic_json(path, {**receipt, 'state': 'completed'})
                return value

            return RunnableLambda(invoke)
        return factory


def table_fingerprints(db):
    # Preserve all scientific data and paid work; metadata upgrades are separate.
    return {name: digest(db.execute(f'select * from {name} order by rowid').fetchall())
            for name in ['samples', 'sample_history', 'calls', 'steps', 'events', 'errors']}


def upgrade(path, old_identity, targets, empty_keys, backup):
    db = sqlite3.connect(path)
    try:
        assert db.execute('pragma integrity_check').fetchone()[0] == 'ok'
        actual = json.loads(db.execute("select value from meta where key='identity'").fetchone()[0])
        new = copy.deepcopy(old_identity)
        assert 'deferred_budget_retry' not in old_identity['pipeline']
        new['pipeline']['deferred_budget_retry'] = policy()
        assert actual in (old_identity, new), 'Unrelated checkpoint change; refusing migration'
        if actual == new:
            assert json.loads(db.execute("select value from meta where key='deferred_budget_targets'").fetchone()[0]) == targets
            assert json.loads(db.execute("select value from meta where key='deferred_budget_empty_keys'").fetchone()[0]) == empty_keys
            return
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            with contextlib.closing(sqlite3.connect(backup)) as dest:
                db.backup(dest)
                assert dest.execute('pragma integrity_check').fetchone()[0] == 'ok'
        before = table_fingerprints(db)
        receipt = {'old_identity_hash': digest(old_identity), 'new_identity_hash': digest(new),
                   'backup': str(backup.relative_to(ROOT)), 'tables_preserved': before,
                   'user_authorized': 'Increase limits and resume original CrossEncoder30 and Union32 separately',
                   'policy': policy(), 'updated_epoch': time.time()}
        with db:
            for key, value in [('identity', new), ('identity_hash', digest(new)),
                               ('deferred_budget_targets', targets), ('deferred_budget_empty_keys', empty_keys),
                               ('deferred_budget_upgrade', receipt)]:
                db.execute('insert or replace into meta(key,value) values (?,?)',
                           (key, json.dumps(value, ensure_ascii=False, sort_keys=True)))
        assert table_fingerprints(db) == before
        atomic_json(path.parent / 'deferred_budget_upgrade.json', receipt)
    finally:
        db.close()


def prepare():
    TASK.mkdir(parents=True, exist_ok=True)
    with RunLock(BASE / 'coordinator.lock'), RunLock(UNION / 'coordinator.lock'):
        manifest_path = TASK / 'manifest.json'
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            assert manifest['policy'] == policy(), 'Retry launcher changed after preparation'
        else:
            manifest = {'policy': policy(), 'groups': {}, 'databases': [], 'created_epoch': time.time()}
            for name, folder, expected in [('cross', BASE, 30), ('union', UNION, 32)]:
                registry = json.loads((folder / 'deferred_questions.json').read_text(encoding='utf-8'))
                targets = {k: v for k, v in registry['items'].items() if v['status'] == 'deferred'}
                assert len(targets) == expected, f'{name}: expected frozen {expected} deferred cases'
                manifest['groups'][name] = {'folder': str(folder.relative_to(ROOT)), 'targets': targets}
                atomic_json(TASK / 'before' / name / 'deferred_questions.json', registry)
                paths = [BASE / 'checkpoints/system_part1.sqlite3'] if name == 'cross' else sorted((UNION / 'cases').glob('question_*/checkpoints/system.sqlite3'))
                assert len(paths) == (1 if name == 'cross' else 61)
                for path in paths:
                    with contextlib.closing(sqlite3.connect(path)) as db:
                        old = json.loads(db.execute("select value from meta where key='identity'").fetchone()[0])
                        assert old['pipeline']['settings']['OPENAI_MODEL'] == 'claude-sonnet-5-5'
                        keys = set(json.loads(db.execute("select value from meta where key='partition'").fetchone()[0])['keys'])
                    manifest['databases'].append({'path': str(path.relative_to(ROOT)), 'identity': old,
                        'targets': sorted(keys & set(targets)),
                        'empty_keys': sorted(k for k in keys & set(targets) if targets[k]['reason'] == 'missing_or_empty_content')})
            atomic_json(manifest_path, manifest)
        for item in manifest['databases']:
            path = ROOT / item['path']
            upgrade(path, item['identity'], item['targets'], item['empty_keys'], TASK / 'before/databases' / item['path'])
        atomic_json(TASK / 'prepared.json', {'policy': policy(), 'database_count': len(manifest['databases']),
                                          'completed_epoch': time.time()})
        return manifest


@contextlib.contextmanager
def installed():
    from evaluation_tools import laptop_sonnet222 as laptop, sonnet55_union61 as union
    suite = laptop.suite
    original = suite.lineage
    old_classes = laptop.DeferringSystemExecution, union.DeferringSystemExecution
    def lineage(*args, **kwargs):
        value = original(*args, **kwargs)
        value['deferred_budget_retry'] = policy()
        return value
    suite.lineage = lineage
    laptop.DeferringSystemExecution = union.DeferringSystemExecution = BudgetExecution
    try:
        yield laptop, union
    finally:
        suite.lineage = original
        laptop.DeferringSystemExecution, union.DeferringSystemExecution = old_classes


def phase(name):
    manifest = json.loads((TASK / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['policy'] == policy()
    with installed() as (laptop, union):
        runner = laptop if name == 'cross' else union
        folder = BASE if name == 'cross' else UNION
        with RunLock(folder / 'coordinator.lock'):
            # Release exactly this frozen cohort once; a second truncation stays deferred.
            marker = TASK / (name + '_released.json')
            if not marker.exists():
                path = folder / 'deferred_questions.json'
                registry = json.loads(path.read_text(encoding='utf-8'))
                for key in manifest['groups'][name]['targets']:
                    value = registry['items'][key]
                    assert value['status'] == 'deferred'
                    value.update(status='released_for_retry', updated_epoch=time.time())
                    registry['history'].append(value.copy())
                atomic_json(path, registry)
                atomic_json(marker, {'targets': sorted(manifest['groups'][name]['targets']), 'epoch': time.time()})
            archive = TASK / 'attempts' / (name + '_' + str(time.time_ns()))
            paths = [folder / n for n in ['stop.json', 'quota_pause.json', 'failure.json']]
            if name == 'union':
                paths += list((folder / 'cases').glob('question_*/quota_pause.json'))
            for path in paths:
                if path.exists():
                    target = archive / path.relative_to(folder)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    path.replace(target)
        return runner.run()


def supervise():
    TASK.mkdir(parents=True, exist_ok=True)
    with RunLock(TASK / 'coordinator.lock'):
        prepare()
        for name, folder in [('cross', BASE), ('union', UNION)]:
            if (TASK / 'stop.json').exists():
                atomic_json(TASK / 'status.json', {'state': 'stopped', 'next_phase': name}); return
            atomic_json(TASK / 'status.json', {'state': 'running', 'phase': name, 'supervisor_pid': os.getpid(), 'updated_epoch': time.time()})
            with (folder / 'runner.stdout.log').open('a', encoding='utf-8') as out, (folder / 'runner.stderr.log').open('a', encoding='utf-8') as err:
                child = subprocess.Popen([sys.executable, '-X', 'utf8', '-X', 'faulthandler', '-u', str(Path(__file__)), name],
                    cwd=ROOT, env={**os.environ, 'OMP_NUM_THREADS': '8', 'MKL_NUM_THREADS': '8'},
                    stdout=out, stderr=err, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                atomic_json(folder / 'launcher.json', {'pid': child.pid, 'supervisor_pid': os.getpid(), 'budget_retry': True})
                code = child.wait()
                atomic_json(folder / 'process_exit.json', {'code': code, 'budget_retry': True, 'epoch': time.time()})
                atomic_json(TASK / (name + '_exit.json'), {'code': code, 'epoch': time.time()})
            if code not in (0, 76):
                atomic_json(TASK / 'status.json', {'state': 'paused', 'phase': name, 'code': code, 'updated_epoch': time.time()}); return
        atomic_json(TASK / 'status.json', {'state': 'finished_attempts', 'updated_epoch': time.time(),
                                         'note': 'Inspect each run status for any deferred/error cases; not an assertion all succeeded'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'supervise', 'cross', 'union', 'status'])
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare(); print('Prepared checkpoint-preserving budget retry')
    elif args.mode == 'supervise':
        supervise()
    elif args.mode == 'status':
        print((TASK / 'status.json').read_text(encoding='utf-8'))
    else:
        try:
            code = phase(args.mode)
        except BaseException as exc:
            atomic_json(TASK / (args.mode + '_failure.json'), {'exception_class': type(exc).__name__, 'epoch': time.time()})
            print('Budget retry stopped:', type(exc).__name__, flush=True)
            raise
        sys.exit(code)

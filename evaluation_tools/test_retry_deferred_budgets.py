"""Offline native graph tests for the authorized deferred budget retry."""
import copy
import contextlib
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import patch

from evaluation_tools import test_system_runtime as fixture
from evaluation_tools.checkpoint_runtime import file_hash, digest
from evaluation_tools.output_limit_defer import DeferredCases, DeferringSystemExecution
from evaluation_tools.parallel_runtime import dispatch
from evaluation_tools.system_runtime import SystemStore, SharedSystemPipeline, partition
from evaluation_tools.retry_deferred_budgets import BudgetExecution, upgrade, table_fingerprints


class Tests(unittest.TestCase):
    def test_native_resume_checker_and_grader_preserves_paid_successes(self):
        from source.generate.generate import Gemini_Generate
        import httpx
        for failing_budget in (600, 500):
            with self.subTest(failing_budget=failing_budget):
                f = fixture.Tests(); f.setUp()
                store = gate = None
                try:
                    m = f.module(); scope = partition(f.dataset, 1)
                    pipeline = SharedSystemPipeline(f.build())
                    deferred = DeferredCases(f.folder, scope)
                    identity = {'pipeline': f.identity, 'stage': 'system', 'dataset': file_hash(f.dataset)}
                    store = SystemStore(f.folder / 'retry.sqlite3', identity, scope)
                    gate = fixture.UnpacedGate(f.folder / 'gate.sqlite3', initial=1, maximum=1, cooldown=0)
                    with store.db:
                        store.put('deferred_budget_targets', [scope['keys'][0]])
                    seen = []; truncated = False
                    def post(url, **kwargs):
                        nonlocal truncated
                        budget = kwargs['json']['max_tokens']; seen.append(budget)
                        native = {2048: 500, 4096: 4096}.get(budget, budget)
                        # Expansion4096 and Checker4096 share a limit; identify
                        # Checker by its unchanged prompt, rather than the budget.
                        messages = str(kwargs['json']['messages'])
                        if budget == 4096 and ('is_grounded' in messages):
                            native = 600
                        body = dict(kwargs['json']); body['max_tokens'] = native
                        response = f.server.post(url, **{**kwargs, 'json': body})
                        if budget == failing_budget and not truncated:
                            truncated = True; data = response.json()
                            data['choices'][0]['finish_reason'] = 'length'
                            return httpx.Response(200, json=data, request=httpx.Request('POST', url))
                        return response
                    def engine(cls):
                        m = f.module(); m._build_orchestrator = pipeline.clone
                        return cls(f.folder, 'system', m, f.identity, store=store, scope=scope,
                                   gate=gate, export_lock=threading.RLock(), deferred=deferred)
                    with patch('httpx.post', post), dispatch(Gemini_Generate, gate):
                        e = engine(DeferringSystemExecution); e.predict(Gemini_Generate, indices=[0])
                        self.assertNotIn(e.keys[0], store.records())
                        self.assertIn(e.keys[0], deferred.keys())
                        paid = store.db.execute('select id,signature,response,active from calls order by id').fetchall()
                        extracts = f.server.extracts; reranks = f.server.reranks; prior = len(seen)
                        deferred.release(); e = engine(BudgetExecution); e.predict(Gemini_Generate, indices=[0])
                        self.assertIn(e.keys[0], store.records())
                        self.assertFalse(gate.halted.is_set())
                        self.assertEqual(seen[prior:], [4096] if failing_budget == 600 else [2048, 8192, 4096])
                        self.assertEqual(store.db.execute('select id,signature,response,active from calls where id<=? order by id', (paid[-1][0],)).fetchall(), paid)
                        self.assertEqual((f.server.extracts, f.server.reranks), (extracts, reranks))
                        self.assertGreater(e.replayed, 0)
                        receipts = [json.loads(p.read_text()) for p in (f.folder / 'observations/budget_receipts').glob('*.json')]
                        self.assertTrue(any(r['state'] == 'completed' and r['effective_max_tokens'] == 4096 for r in receipts))
                        # A second resume must not call the API again for completed sample.
                        count = len(seen); engine(BudgetExecution).predict(Gemini_Generate, indices=[0])
                        self.assertEqual(len(seen), count)
                finally:
                    if gate: gate.close()
                    if store: store.close()
                    f.tearDown()

    def test_identity_upgrade_only_adds_policy_and_preserves_tables(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'state.sqlite3'
            old = {'pipeline': {'settings': {'OPENAI_MODEL': 'fixture'}}, 'stage': 'system', 'dataset': 'fixture'}
            scope = {'keys': ['000000:a'], 'dataset_sha256': 'fixture'}
            store = SystemStore(path, old, scope)
            store.sample('000000:a', {'system_answer': 'preserved'}, True)
            store.response('000000:a', 0, 'native', 'preserved paid response', 1)
            before = table_fingerprints(store.db); store.close()
            # Production receipts require backup below workspace; use patched ROOT for temp test.
            with patch('evaluation_tools.retry_deferred_budgets.ROOT', Path(td)):
                upgrade(path, old, ['000000:a'], [], Path(td) / 'backup.sqlite3')
                upgrade(path, old, ['000000:a'], [], Path(td) / 'backup.sqlite3')
                with contextlib.closing(sqlite3.connect(path)) as db:
                    self.assertEqual(table_fingerprints(db), before)
                    new = json.loads(db.execute("select value from meta where key='identity'").fetchone()[0])
                    self.assertEqual(new.pop('stage'), old['stage'])
                    new['pipeline'].pop('deferred_budget_retry')
                    self.assertEqual(new, {k:v for k,v in old.items() if k!='stage'})
                changed = copy.deepcopy(old); changed['dataset'] = 'other'
                with self.assertRaises(AssertionError):
                    upgrade(path, changed, [], [], Path(td) / 'bad.sqlite3')

    def test_known_empty_response_is_deferred_and_other_error_still_stops_gate(self):
        from source.generate.openai_compat import ModelResponseError
        f = fixture.Tests(); f.setUp()
        store = gate = None
        try:
            m = f.module(); scope = partition(f.dataset, 1); deferred = DeferredCases(f.folder, scope)
            store = SystemStore(f.folder / 'empty.sqlite3', {'pipeline': f.identity, 'stage': 'system', 'dataset': file_hash(f.dataset)}, scope)
            gate = fixture.UnpacedGate(f.folder / 'gate.sqlite3', initial=1, maximum=1, cooldown=0)
            e = BudgetExecution(f.folder, 'system', m, f.identity, store=store, scope=scope,
                                gate=gate, export_lock=threading.RLock(), deferred=deferred)
            with store.db: store.put('deferred_budget_empty_keys', [scope['keys'][221]])
            e.select(scope['keys'][221])
            with self.assertRaises(ModelResponseError):
                with e.observe_quota(3): raise ModelResponseError('missing_or_empty_content')
            self.assertFalse(gate.halted.is_set())
            self.assertEqual(deferred.data['items'][e.current]['reason'], 'missing_or_empty_content')
            e.select(scope['keys'][0])
            with self.assertRaises(ModelResponseError):
                with e.observe_quota(3): raise ModelResponseError('missing_or_empty_content')
            self.assertTrue(gate.halted.is_set())
        finally:
            if gate: gate.close()
            if store: store.close()
            f.tearDown()


if __name__ == '__main__': unittest.main()

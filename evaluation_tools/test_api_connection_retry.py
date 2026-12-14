import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

from evaluation_tools.api_connection_retry import ConnectionRetry, DELAYS
from evaluation_tools.checkpoint_runtime import ApiPause
from evaluation_tools.parallel_runtime import ACTIVE, NetworkGate, dispatch


class FakeClock:
    def __init__(self): self.value = 10000.0
    def now(self): return self.value
    def sleep(self, delay): self.value += delay


class DummyGenerator:
    def _make_model(self): pass


class Tests(unittest.TestCase):
    def run_case(self, responses, *, retry=True, check=None):
        with TemporaryDirectory() as folder:
            run = Path(folder)
            clock = FakeClock()
            gate = NetworkGate(run/'ledger.sqlite3', initial=1, maximum=1,
                               cooldown=0, clock=clock.now, wall=clock.now)
            execution = SimpleNamespace(current='000039:fixture', ordinal=3, stage='system')
            execution.guard_pause = lambda: None
            def pause(info, ordinal):
                gate.stop(info['reason'])
                raise ApiPause(info['reason'], info['http_status'])
            execution.pause = pause
            policy = ConnectionRetry(run, sleeper=clock.sleep, clock=clock.now) if retry else None
            token = ACTIVE.set(execution)
            payload = {'model':'gpt-6.2-sol','messages':[{'role':'user','content':'fixture'}],
                       'max_tokens':500,'temperature':0.0,'top_p':1.0}
            saved = copy.deepcopy(payload)
            request = httpx.Request('POST','https://api.shopaikey.com/v1/chat/completions')
            effects = [httpx.Response(x,json={'choices':[]},request=request) if isinstance(x,int) else x for x in responses]
            try:
                with patch('httpx.post',side_effect=effects) as transport:
                    with dispatch(DummyGenerator,gate,retry_policy=policy):
                        try:
                            result = httpx.post(str(request.url),json=payload,headers={'Authorization':'offline-fixture'},timeout=600)
                            error = None
                        except BaseException as exc:
                            result, error = None, exc
                    self.assertEqual(payload,saved)
                    self.assertTrue(all(c.kwargs['json']==saved for c in transport.call_args_list))
                    self.assertTrue(all(c.kwargs['timeout']==600 for c in transport.call_args_list))
                    rows = gate.db.execute('select http_status,error_kind,dispatched,ended from network_attempts order by id').fetchall()
                    self.assertEqual(transport.call_count,len(rows))
                    self.assertEqual(gate.active,0)
                    self.assertTrue(all(row[3] is not None for row in rows))
                    status = json.loads((run/'retry_status.json').read_text()) if (run/'retry_status.json').exists() else None
                    check(result,error,rows,status,gate,clock)
            finally:
                ACTIVE.reset(token)
                gate.close()

    def test_connection_recovers_same_payload_and_each_attempt_is_gated(self):
        def check(result,error,rows,status,gate,clock):
            self.assertIsNone(error)
            self.assertEqual(result.status_code,200)
            self.assertEqual([r[:2] for r in rows],[(None,'ConnectTimeout'),(None,'ConnectError'),(200,None)])
            self.assertEqual([r[2] for r in rows],[10000,10005,10015])
            self.assertFalse(gate.halted.is_set())
            self.assertEqual(status['state'],'recovered')
            self.assertEqual(status['retry_number'],2)
        self.run_case([httpx.ConnectTimeout('fixture'),httpx.ConnectError('fixture'),200],check=check)

    def test_exhaustion_stops_after_initial_plus_five_attempts(self):
        def check(result,error,rows,status,gate,clock):
            self.assertIsInstance(error,httpx.ConnectTimeout)
            self.assertEqual(len(rows),6)
            self.assertEqual(clock.value,10000+sum(DELAYS))
            self.assertTrue(gate.halted.is_set())
            self.assertEqual(status['state'],'stopped')
        self.run_case([httpx.ConnectTimeout('fixture') for _ in range(6)],check=check)

    def test_ambiguous_read_errors_not_retried(self):
        for error in (httpx.ReadTimeout('fixture'),httpx.WriteTimeout('fixture'),httpx.RemoteProtocolError('fixture')):
            def check(result,exc,rows,status,gate,clock):
                self.assertIs(exc,error)
                self.assertEqual(len(rows),1)
                self.assertTrue(gate.halted.is_set())
            self.run_case([error],check=check)

    def test_http_errors_and_quota_do_not_retry(self):
        for code in (400,401,402,403,429,500,502,503,504):
            def check(result,error,rows,status,gate,clock):
                self.assertEqual(len(rows),1)
                self.assertTrue(gate.halted.is_set())
                if code in (401,402,403,429): self.assertIsInstance(error,ApiPause)
                else: self.assertEqual(result.status_code,code)
            self.run_case([code],check=check)

    def test_existing_dispatch_default_still_stops_without_retry(self):
        def check(result,error,rows,status,gate,clock):
            self.assertIsInstance(error,httpx.ConnectTimeout)
            self.assertEqual(len(rows),1)
            self.assertIsNone(status)
            self.assertTrue(gate.halted.is_set())
        self.run_case([httpx.ConnectTimeout('fixture')],retry=False,check=check)

    def test_backoff_obeys_pause_without_sending_again(self):
        policy = ConnectionRetry(Path('.'))
        execution = SimpleNamespace(current='000039:fixture',ordinal=3,
            guard_pause=lambda: (_ for _ in ()).throw(ApiPause('explicit_stop')))
        with patch.object(policy,'record'), self.assertRaises(ApiPause):
            policy.wait(execution,'ConnectTimeout',0)

    def test_native_system_checkpoint_commits_only_success_and_skips_completed(self):
        import threading
        from evaluation_tools.checkpoint_runtime import digest, file_hash
        from evaluation_tools.system_runtime import SharedSystemPipeline, SystemExecution, SystemStore
        from evaluation_tools.test_parallel_runtime import UnpacedGate
        from evaluation_tools.test_system_runtime import Tests as Fixture
        fixture = Fixture('runTest')
        fixture.setUp()
        store = gate = None
        try:
            module = fixture.module()
            run = module.CACHE.parent
            scope = {'first':1,'last':1,'count':1,'full_total':722,
                     'keys':['000000:'+digest(fixture.rows[0])]}
            identity = {'fixture':'connection-retry-checkpoint'}
            store = SystemStore(run/'checkpoints/system_part1.sqlite3',
                {'pipeline':identity,'stage':'system','dataset':file_hash(fixture.dataset)},scope)
            pipeline = SharedSystemPipeline(fixture.build())
            module._build_orchestrator = pipeline.clone
            gate = UnpacedGate(run/'ledger.sqlite3',initial=1,maximum=1,cooldown=0)
            engine = SystemExecution(run,'system',module,identity,store=store,scope=scope,
                gate=gate,export_lock=threading.RLock(),stop_on_quota=True)
            clock = FakeClock()
            policy = ConnectionRetry(run,sleeper=clock.sleep,clock=clock.now)
            failed_once = False
            def transport(url,**kwargs):
                nonlocal failed_once
                if kwargs['json']['max_tokens']==500 and not failed_once:
                    failed_once = True
                    raise httpx.ConnectTimeout('offline fixture')
                return fixture.server.post(url,**kwargs)
            from source.generate.generate import Gemini_Generate
            with patch('httpx.post',side_effect=transport) as post:
                with dispatch(Gemini_Generate,gate,retry_policy=policy):
                    engine.predict(Gemini_Generate,indices=[0])
                    first_count = post.call_count
                    engine.predict(Gemini_Generate,indices=[0])
                    self.assertEqual(post.call_count,first_count)
            self.assertEqual(len(store.records()),1)
            self.assertEqual(next(iter(store.records().values()))['system_answer'],'Đáp án fixture')
            self.assertEqual(store.db.execute('select count(*) from errors').fetchone()[0],0)
            self.assertEqual(store.db.execute('select count(*) from calls where active=1').fetchone()[0],len(fixture.server.requests))
            self.assertEqual(gate.db.execute('select count(*) from network_attempts where error_kind=?',('ConnectTimeout',)).fetchone()[0],1)
            self.assertFalse(gate.halted.is_set())
        finally:
            if store is not None: store.close()
            if gate is not None: gate.close()
            fixture.tearDown()


if __name__ == '__main__':
    unittest.main()

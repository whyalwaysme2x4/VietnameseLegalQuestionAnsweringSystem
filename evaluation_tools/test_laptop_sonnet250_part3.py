"""Native graph scope, CrossEncoder and checkpoint tests; no paid requests."""
import functools
import json
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evaluation_tools import test_system_runtime as fixture
from evaluation_tools import laptop_sonnet250_part3 as runner
from evaluation_tools.checkpoint_runtime import file_hash
from evaluation_tools.output_limit_defer import DeferredCases
from evaluation_tools.parallel_runtime import dispatch
from evaluation_tools.system_runtime import SystemStore,partition
from evaluation_tools.retry_deferred_budgets import BudgetExecution


class Tests(unittest.TestCase):
    def test_part3_exact_range_and_rejects_other_partition(self):
        f=fixture.Tests();f.setUp()
        try:
            scope=partition(f.dataset,3);values=runner.indices(scope)
            self.assertEqual((len(values),values[0],values[-1]),(250,472,721))
            self.assertFalse(set(values)&set(range(472)))
            with self.assertRaises(AssertionError):runner.indices(partition(f.dataset,2))
        finally:f.tearDown()

    def test_native_cross_top5_empty_defer_next_sample_complete_and_replay(self):
        from source.generate.generate import Gemini_Generate
        import httpx
        f=fixture.Tests();f.setUp();store=gate=None
        try:
            scope=partition(f.dataset,3);m=f.module(3)
            store=SystemStore(f.folder/'part3.sqlite3',{'pipeline':f.identity,'stage':'system','dataset':file_hash(f.dataset)},scope)
            runner.configure_store(store,scope)
            self.assertEqual(store.get('deferred_budget_empty_keys'),scope['keys'])
            gate=fixture.UnpacedGate(f.folder/'gate.sqlite3',initial=1,maximum=1,cooldown=0)
            deferred=DeferredCases(f.folder,scope);base=f.build();contexts=[]
            original=base.extract_utils.predict
            @functools.wraps(original)
            def extract(*args,**kwargs):
                contexts.append(kwargs.get('contexts',args[0] if args else None))
                return original(*args,**kwargs)
            base.extract_utils.predict=extract
            pipeline=runner.laptop.LaptopPipeline(base)
            failed=False;seen=[]
            def post(url,**kwargs):
                nonlocal failed
                budget=kwargs['json']['max_tokens'];seen.append(budget)
                native=500 if budget==2048 else 600 if budget==4096 and 'is_grounded' in str(kwargs['json']['messages']) else budget
                if budget==2048 and not failed:
                    failed=True
                    return httpx.Response(200,json={'choices':[{'finish_reason':'stop','message':{'content':''}}]},request=httpx.Request('POST',url))
                body=dict(kwargs['json']);body['max_tokens']=native
                return f.server.post(url,**{**kwargs,'json':body})
            def engine():
                module=f.module(3);module._build_orchestrator=pipeline.clone
                return BudgetExecution(f.folder,'system',module,f.identity,store=store,scope=scope,gate=gate,
                                       export_lock=threading.RLock(),stop_on_quota=True,deferred=deferred)
            with patch('httpx.post',post),dispatch(Gemini_Generate,gate):
                e=engine();e.predict(Gemini_Generate,indices=[472])
                self.assertIn(e.keys[472],deferred.keys());self.assertFalse(gate.halted.is_set())
                self.assertNotIn(e.keys[472],store.records())
                e=engine();e.predict(Gemini_Generate,indices=[473])
                self.assertIn(e.keys[473],store.records());self.assertFalse(gate.halted.is_set())
                self.assertEqual(len(contexts),2);self.assertTrue(all(len(c)==5 for c in contexts))
                self.assertTrue(contexts[0][0].startswith('Văn bản 4'))
                count=len(seen);e.predict(Gemini_Generate,indices=[473]);self.assertEqual(len(seen),count)
                with self.assertRaises(ValueError):engine().predict(Gemini_Generate,indices=[471])
                self.assertEqual(len(seen),count)
                # Partial scorer reports the actual completed count, not250.
                fake_base=SimpleNamespace(rerank_utils=SimpleNamespace(model_finetune=SimpleNamespace(model=SimpleNamespace(to=lambda device:None))),embedding=f.embedder())
                with patch.object(runner,'RUN',f.folder),patch('torch.cuda.empty_cache'):
                    report=runner.score_completed(e,fake_base)
                self.assertEqual(report['n_scored'],1);self.assertFalse(report['completion_metadata']['is_complete_part'])
                self.assertFalse((f.folder/'completed_bundle.json').exists())
        finally:
            if gate:gate.close()
            if store:store.close()
            f.tearDown()

    def test_resume_configuration_rejects_scope_change(self):
        f=fixture.Tests();f.setUp();store=None
        try:
            scope=partition(f.dataset,3)
            store=SystemStore(f.folder/'state.sqlite3',{'pipeline':f.identity,'stage':'system','dataset':file_hash(f.dataset)},scope)
            runner.configure_store(store,scope);runner.configure_store(store,scope)
            with store.db:store.put('deferred_budget_empty_keys',scope['keys'][:-1])
            with self.assertRaises(AssertionError):runner.configure_store(store,scope)
        finally:
            if store:store.close()
            f.tearDown()


if __name__=='__main__':unittest.main()

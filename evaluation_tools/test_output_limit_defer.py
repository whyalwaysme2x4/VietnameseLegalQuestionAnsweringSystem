import copy
import json
from pathlib import Path
import tempfile
import threading
import concurrent.futures
import unittest
from unittest.mock import patch

from evaluation_tools.output_limit_defer import DeferredCases,DeferringSystemExecution,is_output_limit,upgrade_identity
from evaluation_tools.checkpoint_runtime import file_hash
from evaluation_tools.system_runtime import SystemStore,SharedSystemPipeline,partition
from evaluation_tools.parallel_runtime import dispatch
from source.generate.openai_compat import ModelResponseError


class Tests(unittest.TestCase):
    def test_only_actual_truncation_is_deferred(self):
        self.assertTrue(is_output_limit(ModelResponseError('truncated_output')))
        self.assertFalse(is_output_limit(ModelResponseError('missing_or_empty_content')))
        self.assertFalse(is_output_limit(RuntimeError('truncated_output')))
    def test_durable_registry_concurrent_marks_and_release(self):
        with tempfile.TemporaryDirectory() as temp:
            keys=[f'{i:06d}:h' for i in range(20)];scope={'keys':keys,'dataset_sha256':'d'}
            r=DeferredCases(temp,scope)
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(lambda k:r.mark(k,6),keys))
            self.assertEqual(DeferredCases(temp,scope).keys(),set(keys))
            r.release();self.assertEqual(r.keys(),set());self.assertEqual(len(r.data['history']),40)
            r.mark(keys[0],6);self.assertEqual(r.keys(),{keys[0]})
            with self.assertRaises(AssertionError):r.mark('999999:other',1)
    def test_seed_ignores_success_and_release_is_not_redeferred_from_old_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);scope={'keys':['000000:a','000001:b'],'dataset_sha256':'d'}
            store=SystemStore(root/'db.sqlite3',{'pipeline':{},'stage':'system','dataset':'d'},scope)
            try:
                store.response('000001:b',6,'sig','resolved',1)
                receipts=root/'observations/api_receipts';receipts.mkdir(parents=True)
                for i,k in enumerate(scope['keys']):
                    (receipts/f'{i}.json').write_text(json.dumps({'sample':k,'ordinal':6,'http_status':200,'finish_reason':'length'}))
                r=DeferredCases(root,scope);r.seed(store);self.assertEqual(r.keys(),{'000000:a'})
                r.release();r=DeferredCases(root,scope);r.seed(store);self.assertEqual(r.keys(),set())
            finally:store.close()
    def test_verified_policy_upgrade_preserves_completed_and_calls(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);oldcode=root/'before.py';oldcode.write_text('old runner')
            scope={'keys':['000000:a'],'dataset_sha256':'d'}
            old={'pipeline':{'files':{'native':'same'},'run_policy':{'runner_sha256':file_hash(oldcode),'profile_sha256':'profile'}},'stage':'system','dataset':'d'}
            p=root/'store.sqlite3';s=SystemStore(p,old,scope);s.sample('000000:a',{'system_answer':'kept'},True);s.response('000000:a',0,'sig','kept response',1);s.close()
            new=copy.deepcopy(old);new['pipeline']['run_policy'].update(runner_sha256='new',defer_truncated_output=True,defer_helper_sha256='helper')
            upgrade_identity(p,new,oldcode);s=SystemStore(p,new,scope)
            try:self.assertEqual(s.records()['000000:a']['system_answer'],'kept');self.assertEqual(s.lookup('000000:a',0,'sig'),(True,'kept response'))
            finally:s.close()
    def test_native_failed_case_does_not_stop_next_and_retry_replays_paid_calls(self):
        # Real native graph and API adapter, fake HTTP/models; no external API.
        from evaluation_tools import test_system_runtime as fixture_module
        from source.generate.generate import Gemini_Generate
        f=fixture_module.Tests();f.setUp()
        try:
            module=f.module();scope=partition(f.dataset,1);deferred=DeferredCases(f.folder,scope)
            pipeline=SharedSystemPipeline(f.build());module._build_orchestrator=pipeline.clone
            store=SystemStore(f.folder/'deferral.sqlite3',{'pipeline':f.identity,'stage':'system','dataset':file_hash(f.dataset)},scope)
            gate=fixture_module.UnpacedGate(f.folder/'gate.sqlite3',initial=2,maximum=2,cooldown=0)
            truncated=False
            def post(url,**kwargs):
                nonlocal truncated
                response=f.server.post(url,**kwargs)
                if kwargs['json']['max_tokens']==600 and not truncated:
                    truncated=True;body=response.json();body['choices'][0]['finish_reason']='length'
                    import httpx
                    return httpx.Response(200,json=body,request=httpx.Request('POST',url))
                return response
            def engine():
                m=f.module();m._build_orchestrator=pipeline.clone
                return DeferringSystemExecution(f.folder,'system',m,f.identity,store=store,scope=scope,gate=gate,export_lock=threading.RLock(),deferred=deferred)
            try:
                with patch('httpx.post',post),dispatch(Gemini_Generate,gate):
                    e=engine();e.predict(Gemini_Generate,indices=[0])
                    self.assertFalse(gate.halted.is_set());self.assertNotIn(e.keys[0],store.records());self.assertIn(e.keys[0],deferred.keys())
                    e=engine();e.predict(Gemini_Generate,indices=[1]);self.assertIn(e.keys[1],store.records());self.assertFalse(gate.halted.is_set())
                    prior=len(f.server.requests);deferred.release();e=engine();e.predict(Gemini_Generate,indices=[0])
                    self.assertIn(e.keys[0],store.records());self.assertEqual(len(f.server.requests)-prior,1)
                    self.assertEqual(f.server.requests[-1]['max_tokens'],600);self.assertEqual(len(store.records()),2)
                    from evaluation_tools.checkpoint_runtime import ApiPause
                    f.server.fail_at=len(f.server.requests)+1
                    with self.assertRaises(ApiPause):engine().predict(Gemini_Generate,indices=[2])
                    self.assertTrue(gate.halted.is_set());self.assertNotIn(e.keys[2],deferred.keys())
            finally:gate.close();store.close()
        finally:f.tearDown()


if __name__=='__main__':unittest.main()

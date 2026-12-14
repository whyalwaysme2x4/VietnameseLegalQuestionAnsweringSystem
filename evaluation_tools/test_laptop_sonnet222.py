import copy
import inspect
import concurrent.futures
import threading
import time
import json
from pathlib import Path
import sqlite3
import tempfile
import types
import unittest
from unittest.mock import patch

from evaluation_tools.laptop_sonnet222 import CrossExecution,migrate_existing,LaptopPipeline,tokenizer_guard,reuse_qdrant_connection
from evaluation_tools.laptop_sonnet222_calibrate import ranking_check
from evaluation_tools.system_runtime import SystemStore
from evaluation_tools.checkpoint_runtime import digest
from evaluation_tools.parallel_runtime import ACTIVE


class OOM(RuntimeError):pass


class FakeModel:
    def __init__(self,always_gpu_oom=False):self.device='cpu';self.model=self;self.calls=[];self.always=always_gpu_oom
    def to(self,device):self.device=device
    def predict(self,pairs,**kwargs):
        self.calls.append((self.device,kwargs['batch_size'],copy.deepcopy(pairs)))
        if self.device=='cuda' and (self.always or kwargs['batch_size']>1):raise OOM()
        return [float(i) for i in range(len(pairs))]


class LaptopTests(unittest.TestCase):
    def torch(self):return types.SimpleNamespace(cuda=types.SimpleNamespace(OutOfMemoryError=OOM,empty_cache=lambda:None))
    def test_gpu_microbatch_preserves_pairs_and_scores(self):
        model=FakeModel();adapter=CrossExecution(model,{'rerank_device':'cuda','rerank_batch':4},self.torch())
        pairs=[('query','doc'+str(i)) for i in range(6)]
        self.assertEqual(adapter.predict(pairs),list(map(float,range(6))))
        self.assertEqual([c[1] for c in model.calls],[4,2,1]);self.assertTrue(all(c[2]==pairs for c in model.calls))
    def test_gpu_oom_cpu_fallback_restores_device(self):
        model=FakeModel(True);events=[];adapter=CrossExecution(model,{'rerank_device':'cuda','rerank_batch':2},self.torch(),events.append)
        self.assertEqual(adapter.predict([('q','d')]),[0.0]);self.assertEqual(model.device,'cuda')
        self.assertEqual(model.calls[-1][0],'cpu');self.assertTrue(events[-1]['cpu_fallback'])
    def test_fatal_inference_not_accepted_as_empty_retrieval(self):
        model=FakeModel();adapter=CrossExecution(model,{'rerank_device':'cpu','rerank_batch':32},self.torch())
        adapter.original=lambda *a,**k:(_ for _ in ()).throw(RuntimeError())
        reasons=[];e=types.SimpleNamespace(had_error=False,gate=types.SimpleNamespace(stop=reasons.append));token=ACTIVE.set(e)
        try:
            with self.assertRaises(RuntimeError):adapter.predict([('q','d')])
            self.assertTrue(e.had_error);self.assertEqual(reasons,['local_rerank_error'])
        finally:ACTIVE.reset(token)
    def test_native_ranking_and_tolerance(self):
        d={'candidates':[{'cross_score':.1},{'cross_score':.9},{'cross_score':.8}], 'cross_top5_indices':[1,2,0]}
        self.assertTrue(ranking_check(d,[.1,.900001,.8])['valid'])
        self.assertFalse(ranking_check(d,[.1,.7,.8])['valid'])
    def test_bert_lock_wrapper_keeps_checkpoint_binding_contract(self):
        def extract(contexts,question):return {0:contexts[0]+question}
        base=types.SimpleNamespace(settings=None,generator=None,qdrant_utils=None,rerank_utils=None,
            planner=object(),grader=object(),checker=object(),extract_utils=types.SimpleNamespace(predict=extract),
            _retrieve_and_rerank=lambda query,entities:[],run=lambda **kwargs:iter([]))
        orch=LaptopPipeline(base).clone()
        bound=inspect.signature(orch.extract_utils.predict).bind(['chunk'],'query')
        self.assertEqual(bound.arguments,{'contexts':['chunk'],'question':'query'})
        e=types.SimpleNamespace(guard_pause=lambda:None);token=ACTIVE.set(e)
        try:self.assertEqual(orch.extract_utils.predict(['chunk'],'query'),{0:'chunkquery'})
        finally:ACTIVE.reset(token)
    def test_shared_tokenizer_is_serialized_without_changing_output(self):
        active=0;peak=0
        def native(text):
            nonlocal active,peak
            active+=1;peak=max(peak,active);time.sleep(.002);active-=1;return text.replace(' ','_')
        module=types.SimpleNamespace(tokenize=native)
        with tokenizer_guard(module),concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(list(pool.map(module.tokenize,['a b']*12)),['a_b']*12)
        self.assertIs(module.tokenize,native);self.assertEqual(peak,1)
    def test_qdrant_connection_reused_without_search_argument_changes(self):
        opens=[];searches=[]
        def search(**kwargs):searches.append(kwargs);return [('doc',.7)]
        connection=types.SimpleNamespace(similarity_search_with_score=search)
        def original():opens.append(True);return connection
        vector=types.SimpleNamespace(Open_Qdrant=original)
        self.assertIs(reuse_qdrant_connection(vector),connection)
        for _ in range(4):
            self.assertEqual(vector.Open_Qdrant().similarity_search_with_score(query='q',k=25,filter={'issuer':'x'},timeout=300),[('doc',.7)])
        self.assertEqual(len(opens),1);self.assertTrue(all(x==searches[0] for x in searches))
    def test_loopback_ipv4_adapter_preserves_public_settings(self):
        calls=[];settings=types.SimpleNamespace(URL_QDRANT_LOCAL='http://localhost:6333/')
        vector=types.SimpleNamespace(setting=settings)
        def original():calls.append(vector.setting.URL_QDRANT_LOCAL);return object()
        vector.Open_Qdrant=original
        connection=reuse_qdrant_connection(vector,True)
        self.assertIs(vector.setting,settings);self.assertEqual(settings.URL_QDRANT_LOCAL,'http://localhost:6333/')
        self.assertEqual(calls,['http://127.0.0.1:6333/']);self.assertIs(vector.Open_Qdrant(),connection)
    def test_verified_checkpoint_migration_preserves_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);old=root/'old.sqlite3';new=root/'new.sqlite3'
            scope={'keys':['k'],'dataset_sha256':'data','part':1}
            pipeline={'settings':{'OPENAI_MODEL':'claude-sonnet-5-5'},'files':{'a':'h'},'run_policy':{'workers':1}}
            before={'pipeline':pipeline,'stage':'system','dataset':'data'}
            s=SystemStore(old,before,scope);s.sample('k',{'system_answer':'answer'},True);s.response('k',0,'sig','raw response',1);s.close()
            original=old.read_bytes();after=copy.deepcopy(before);after['pipeline']['run_policy']={'workers':4}
            migrate_existing(new,after,scope,old)
            self.assertEqual(original,old.read_bytes())
            s=SystemStore(new,after,scope)
            try:
                self.assertEqual(s.records()['k']['system_answer'],'answer');self.assertEqual(s.lookup('k',0,'sig'),(True,'raw response'))
                self.assertTrue(s.get('execution_migration')['old_database_untouched'])
            finally:s.close()
            changed=copy.deepcopy(after);changed['pipeline']['files']['a']='different'
            with self.assertRaises(AssertionError):migrate_existing(root/'bad.sqlite3',changed,scope,old)
            self.assertFalse((root/'bad.sqlite3').exists())


if __name__=='__main__':unittest.main()

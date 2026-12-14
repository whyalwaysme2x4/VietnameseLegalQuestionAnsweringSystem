"""Offline contract tests for the original-dataset CrossEncoder ablation."""
import ast
import contextlib
import concurrent.futures
import copy
import csv
import io
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evaluation_tools import original20_rerank_ab as ab
from evaluation_tools.checkpoint_runtime import digest,file_hash
from evaluation_tools.parallel_runtime import dispatch
from evaluation_tools.system_runtime import SystemExecution,SystemStore,SharedSystemPipeline
from evaluation_tools.test_parallel_runtime import UnpacedGate
from evaluation_tools.test_system_runtime import FakeHttp,Tests as Fixtures
from source.rerank.utils_rerank import Rerank_Utils,RRFOnly_Utils

class Tests(unittest.TestCase):
    def test_original_ast_dataset_and_first20_scope(self):
        self.assertTrue(ab.audit()['native_eval_only_wiring_changed'])
        rows,scope=ab.scope_for()
        self.assertEqual((len(rows),scope['count'],scope['last']),(722,20,20))
        self.assertEqual(scope['keys'],[f'{i:06d}:{digest(r)}' for i,r in enumerate(rows[:20])])
        with tempfile.TemporaryDirectory() as t:
            a=ab.module_for('with_rerank',Path(t));b=ab.module_for('without_rerank',Path(t))
            self.assertEqual(a.score.__code__.co_code,b.score.__code__.co_code)
            self.assertEqual(a._run_one.__code__.co_code,b._run_one.__code__.co_code)
    def test_no_crossencoder_top5_same_rrf_and_native_cleanup(self):
        from langchain_core.documents import Document
        docs=[(Document(page_content=f'Văn_bản {i} . mẫu , dấu !',metadata={'id':i}),1.0) for i in range(8)]
        obj=RRFOnly_Utils();pool=obj.reciprocal_rank_fusion([docs,docs[::-1]])
        frozen=copy.deepcopy(pool)
        no=obj.rerank_documents_finetune('q',pool)
        native=object.__new__(Rerank_Utils)
        native.model_finetune=SimpleNamespace(predict=lambda pairs:list(range(len(pairs))))
        with patch('source.model.rerank_model_finetune.CrossEncoder',side_effect=AssertionError('Must not load model')):
            RRFOnly_Utils()
            result=obj.rerank_documents_finetune('q',pool)
        yes=native.rerank_documents_finetune('q',pool)
        self.assertEqual(pool,frozen)
        self.assertEqual([v['doc_metadata']['id'] for c,v in result],[v['doc_metadata']['id'] for c,v in pool[:5]])
        native_text={v['doc_metadata']['id']:c for c,v in yes}
        for content,info in no:
            if info['doc_metadata']['id'] in native_text:self.assertEqual(content,native_text[info['doc_metadata']['id']])
        self.assertEqual(obj.rerank_documents_finetune('q',[]),[])
        with self.assertRaises(ValueError):obj.rerank_documents_finetune('q',pool*7)
    def test_two_arms_checkpoint_isolation_citations_and_no_question21(self):
        from source.generate.generate import Gemini_Generate
        fixture=Fixtures('runTest');fixture.setUp()
        try:
            root=fixture.folder
            modules={};stores={};engines={};pipes={}
            rows,scope=ab.scope_for()
            scope={**scope,'dataset_sha256':file_hash(fixture.dataset),
                'keys':[f'{i:06d}:{digest(r)}' for i,r in enumerate(fixture.rows[:20])]}
            base=fixture.build();other=copy.copy(base);other.rerank_utils=RRFOnly_Utils()
            local=threading.RLock();gate=UnpacedGate(root/'dispatch.sqlite3',initial=2,maximum=2,cooldown=0)
            try:
                for arm,orch in [('with_rerank',base),('without_rerank',other)]:
                    folder=root/arm;folder.mkdir()
                    module=ab.module_for(arm,folder);module.DATASET=fixture.dataset
                    ident={'fixture':True,'arm':arm}
                    store=SystemStore(folder/'checkpoints/system_part1.sqlite3',
                        {'pipeline':ident,'stage':'system','dataset':file_hash(fixture.dataset)},scope)
                    pipe=SharedSystemPipeline(orch);pipe.local_lock=local
                    module._build_orchestrator=pipe.clone
                    engine=SystemExecution(folder,'system',module,ident,store=store,scope=scope,
                        gate=gate,export_lock=threading.RLock(),stop_on_quota=True)
                    modules[arm]=module;stores[arm]=store;engines[arm]=engine;pipes[arm]=pipe
                def work(arm,index):
                    module=ab.module_for(arm,root/arm);module.DATASET=fixture.dataset
                    module._build_orchestrator=pipes[arm].clone
                    engine=SystemExecution(root/arm,'system',module,{'fixture':True,'arm':arm},
                        store=stores[arm],scope=scope,gate=gate,export_lock=engines[arm].export_lock,stop_on_quota=True)
                    engine.predict(Gemini_Generate,indices=[index])
                with patch('httpx.post',fixture.server.post),dispatch(Gemini_Generate,gate):
                    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                        futures=[pool.submit(work,arm,i) for arm in ab.ARMS for i in [0,1]]
                        for f in futures:f.result(timeout=30)
                    before=len(fixture.server.requests)
                    for arm in ab.ARMS:engines[arm].predict(Gemini_Generate,indices=[0,1])
                    self.assertEqual(before,len(fixture.server.requests))
                    with self.assertRaises(ValueError):engines['without_rerank'].predict(Gemini_Generate,indices=[20])
                self.assertEqual(fixture.server.reranks,2)
                self.assertEqual(len(fixture.server.requests),20)
                self.assertEqual(fixture.server.cpu_maximum,1)
                for arm in ab.ARMS:
                    self.assertEqual(len(stores[arm].records()),2)
                    self.assertEqual(engines[arm].ordered_records()[0]['n_references'],1)
            finally:
                for store in stores.values():store.close()
                gate.close()
        finally:fixture.tearDown()

if __name__=='__main__':unittest.main()

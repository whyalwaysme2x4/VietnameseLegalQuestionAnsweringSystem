import copy
import json
from pathlib import Path
import threading
import unittest
from unittest.mock import patch
from evaluation_tools.union_sources import union_top5,chunk_key,merge_mixed


def doc(i):return (f'Đoạn_văn_{i}',{'score':.1,'doc_metadata':{'_id':str(i),'Article':f'Điều{i}'}})


class Tests(unittest.TestCase):
    def test_disjoint_union_contains_both_top5_in_fixed_order(self):
        pool=[doc(i) for i in range(12)];before=copy.deepcopy(pool);cross=list(reversed(pool[-5:]))
        selected=union_top5(pool,cross)
        self.assertEqual([d[1]['doc_metadata']['_id'] for d in selected],['0','1','2','3','4','11','10','9','8','7'])
        self.assertEqual(pool,before);self.assertEqual(len(selected),10)
    def test_overlap_deduplication_and_native_cleaning(self):
        pool=[doc(i) for i in range(8)];cross=[('Đoạn văn '+str(i),pool[i][1]) for i in [1,2,3,4,5]]
        selected=union_top5(pool,cross)
        self.assertEqual(len(selected),6);self.assertEqual(selected[0][0],'Đoạn văn 0')
        self.assertEqual(len({chunk_key(d) for d in selected}),6)
    def test_no_silent_crossencoder_failure_or_foreign_pool(self):
        with self.assertRaises(ValueError):union_top5([doc(1)],[])
        with self.assertRaises(ValueError):union_top5([doc(1)],[doc(9)])
    def test_mixed_assembly_keeps_provenance_and_does_not_pick_best_score(self):
        old=[{'position':n,'question':f'q{n}','answer':'ref','domain':'d','system_answer':'old',
              'cosine':.9,'rouge_l':.5,'token_f1':.3} for n in [1,2]]
        new=[{**old[1],'system_answer':'new lower score','cosine':.1}]
        mixed=merge_mixed(old,new,[2])
        self.assertEqual(mixed[0]['system_answer'],'old');self.assertEqual(mixed[1]['system_answer'],'new lower score')
        self.assertEqual([x['selection_method'] for x in mixed],['crossencoder_top5_baseline','union_rrf5_cross5'])
        self.assertNotIn('cosine',mixed[0]);self.assertEqual(mixed[1]['baseline_cosine'],.9)
        with self.assertRaises(AssertionError):merge_mixed(old,[],[2])
    def test_exact_selected61_from_frozen_baseline(self):
        from evaluation_tools.sonnet55_union61 import read_baseline
        rows,selected=read_baseline();self.assertEqual(len(rows),192);self.assertEqual(len(selected),61)
        self.assertEqual(len([r for r in rows if int(r['position']) not in selected]),131)
    def test_native_full_graph_receives_all10_chunks(self):
        from evaluation_tools import test_system_runtime as fixture_module
        from evaluation_tools.parallel_runtime import dispatch
        from evaluation_tools.system_runtime import SystemStore,SystemExecution,SharedSystemPipeline,partition
        from evaluation_tools.checkpoint_runtime import file_hash,unpack
        from source.generate.generate import Gemini_Generate
        from langchain_core.documents import Document
        f=fixture_module.Tests();f.setUp()
        try:
            m=f.module();scope=partition(f.dataset,1);scope.update(first=2,last=2,count=1,keys=scope['keys'][1:2])
            base=f.build()
            def search(query,top_k=25,filter=None):return [(Document(page_content=f'Đoạn_văn_{i}',metadata={'_id':str(i),'SoHieu':'law','Article':f'Điều {i}'}),1.0) for i in range(12)]
            base.qdrant_utils.search_documents=search
            original=base.rerank_utils.rerank_documents_finetune
            base.rerank_utils.rerank_documents_finetune=lambda query,documents:union_top5(documents,original(query,documents))
            pipeline=SharedSystemPipeline(base);m._build_orchestrator=pipeline.clone
            store=SystemStore(f.folder/'union.sqlite3',{'pipeline':f.identity,'stage':'system','dataset':file_hash(f.dataset)},scope)
            gate=fixture_module.UnpacedGate(f.folder/'gate.sqlite3',initial=2,maximum=2,cooldown=0)
            try:
                e=SystemExecution(f.folder,'system',m,f.identity,store=store,scope=scope,gate=gate,export_lock=threading.RLock())
                with patch('httpx.post',f.server.post),dispatch(Gemini_Generate,gate):e.predict(Gemini_Generate,indices=[1])
                self.assertEqual(len(store.records()),1);self.assertFalse(gate.halted.is_set())
                spans=[unpack(json.loads(v)) for v, in store.db.execute("select value from steps where name='bert_extract'")]
                self.assertEqual(list(spans[0]),list(range(10)))
                request=next(r for r in f.server.requests if r['max_tokens']==8192)
                text=' '.join(x['content'] for x in request['messages'])
                self.assertIn('Đoạn văn 0',text);self.assertIn('Đoạn văn 11',text)
                self.assertEqual({r['max_tokens'] for r in f.server.requests},{800,4096,500,8192,600})
            finally:gate.close();store.close()
        finally:f.tearDown()


if __name__=='__main__':unittest.main()

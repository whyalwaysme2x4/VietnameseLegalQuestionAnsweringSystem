import json
from pathlib import Path
import threading
import unittest
from unittest.mock import patch
import httpx
from evaluation_tools import system_parallel_pilot as pilot
from evaluation_tools.checkpoint_runtime import file_hash,digest
from evaluation_tools.parallel_runtime import ACTIVE,dispatch
from evaluation_tools.system_runtime import SharedSystemPipeline,SystemStore,SystemExecution
from evaluation_tools.test_parallel_runtime import UnpacedGate
from evaluation_tools.test_system_runtime import Tests as Fixture
from source.generate.generate import Gemini_Generate
from source.rerank.utils_rerank import RRFOnly_Utils


class Tests(unittest.TestCase):
    def setUp(self):
        self.fixture=Fixture('runTest');self.fixture.setUp()
        self.root=self.fixture.folder
        self.module=self.fixture.module()
        self.run=self.module.CACHE.parent
        base=self.fixture.build();base.rerank_utils=RRFOnly_Utils()
        self.pipeline=SharedSystemPipeline(base)
        self.lock=threading.RLock();self.store=None;self.gate=None
        self.identity={'fixture':'parallel_pilot'}
        self.statuses=[]

    def tearDown(self):
        if self.gate:self.gate.close()
        if self.store:self.store.close()
        self.fixture.tearDown()

    def prepare(self,last=23):
        with patch.object(pilot,'scope_for',return_value=(self.fixture.rows,{'schema':1,'part':1,'full_total':722})):
            self.scope=pilot.make_scope(4,last)
        self.store=SystemStore(self.run/'checkpoints/system_part1.sqlite3',
            {'pipeline':self.identity,'stage':'system','dataset':file_hash(self.fixture.dataset)},self.scope)
        self.keys=[f'{i:06d}:{digest(row)}' for i,row in enumerate(self.fixture.rows)]

    def worker(self,index):
        module=pilot.module_for('without_rerank',self.run);module.DATASET=self.fixture.dataset
        module._build_orchestrator=self.pipeline.clone
        engine=SystemExecution(self.run,'system',module,self.identity,store=self.store,scope=self.scope,
            gate=self.gate,export_lock=self.lock,stop_on_quota=True)
        engine.predict(Gemini_Generate,indices=[index])

    def execute(self,transport):
        self.gate=UnpacedGate(self.run/'checkpoints/api_dispatch.sqlite3',initial=4,maximum=8,cooldown=0)
        missing=[i for i in range(self.scope['first']-1,self.scope['last']) if self.keys[i] not in self.store.records()]
        with patch('httpx.post',transport),dispatch(Gemini_Generate,self.gate),pilot.observe_parallel_api(self.run,'fixture'):
            result=pilot.run_jobs(self.run,missing,self.worker,self.store,self.keys,self.gate,
                lambda state,**extra:self.statuses.append((state,extra)),poll=.001,
                memory=lambda:{'commit_gib':4,'physical_gib':2})
        self.gate.close();self.gate=None
        return result

    def test_exact_twenty_scope_parallel_isolation_citations_default_and_resume(self):
        real_scope=pilot.make_scope()
        self.assertEqual((real_scope['first'],real_scope['last'],real_scope['count']),(4,23,20))
        self.assertEqual(len(real_scope['keys']),20)
        self.assertTrue(real_scope['keys'][0].startswith('000003:'))
        self.assertTrue(real_scope['keys'][-1].startswith('000022:'))
        self.prepare()
        result=self.execute(self.fixture.server.post)
        self.assertEqual(result['worker_errors'],[])
        self.assertEqual(set(self.store.records()),set(self.scope['keys']))
        self.assertGreater(result['peak_active_questions'],1)
        self.assertLessEqual(result['peak_active_questions'],8)
        self.assertEqual(self.fixture.server.cpu_maximum,1)
        self.assertEqual(self.fixture.server.reranks,0)
        self.assertEqual(self.fixture.server.builds,1)
        files=list((self.run/'observations').rglob('call_*.json'))
        self.assertEqual(len(files),100)
        grouped={}
        for path in files:
            metadata=json.loads(path.read_text(encoding='utf-8'))
            grouped.setdefault(metadata['sample_key'],[]).append(metadata['ordinal'])
            self.assertFalse(metadata['reasoning_effort_override_present'])
        self.assertEqual(set(grouped),set(self.scope['keys']))
        self.assertTrue(all(sorted(v)==list(range(5)) for v in grouped.values()))
        self.assertTrue(all(row['n_references']==1 for row in self.store.records().values()))
        requests=len(self.fixture.server.requests)
        self.execute(self.fixture.server.post)
        self.assertEqual(len(self.fixture.server.requests),requests)
        with self.assertRaises(ValueError):self.worker(2)
        with self.assertRaises(ValueError):self.worker(23)
        for request in self.fixture.server.requests:
            self.assertNotIn('reasoning_effort',request);self.assertNotIn('thinking',request)

    def test_transport_failure_keeps_partial_checkpoints_and_resumes_without_repaying_saved_plans(self):
        self.prepare(last=6)
        seen=[];failure_lock=threading.Lock();failed=[False]
        def transport(url,**kwargs):
            execution=ACTIVE.get();budget=kwargs['json']['max_tokens']
            with failure_lock:
                if budget==8192 and not failed[0]:
                    failed[0]=True
                    raise httpx.ConnectTimeout('Offline simulated transport error')
                seen.append((execution.current,budget))
            return self.fixture.server.post(url,**kwargs)
        first=self.execute(transport)
        self.assertTrue(failed[0]);self.assertLess(len(self.store.records()),3)
        with self.store.lock:
            saved=[sample for sample, in self.store.db.execute('select distinct sample from calls where ordinal=0 and active=1')]
        self.assertTrue(saved)
        self.execute(transport)
        self.assertEqual(len(self.store.records()),3)
        for key in saved:self.assertEqual(seen.count((key,800)),1)

    def test_operator_stop_does_not_dispatch_new_questions(self):
        self.prepare(last=6)
        (self.run/'stop.json').write_text('{}',encoding='utf-8')
        result=self.execute(self.fixture.server.post)
        self.assertEqual(len(self.fixture.server.requests),0)
        self.assertEqual(result['unstarted_positions'],[4,5,6])


if __name__=='__main__':unittest.main()

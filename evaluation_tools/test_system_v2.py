"""Offline integration checks; fake embedding scores are never benchmark results."""
import contextlib
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation_tools import system_v2 as v2
from evaluation_tools.system_runtime import SystemStore

class FakeEmbedder:
    @property
    def embeddings_bkai(self): return self
    def embed_documents(self,texts): return [[1.0,0.0] for _ in texts]

class SystemV2Tests(unittest.TestCase):
    def setUp(self):
        temp_root=v2.ROOT/'tmp'; temp_root.mkdir(exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(prefix='system_v2_test_',dir=temp_root)
        self.run=Path(self.temp.name).resolve()
        self.assertIn(temp_root.resolve(),self.run.parents)
        self.rich,self.scope=v2.rows_and_scope()
        self.identity={'pipeline':{'settings':{'LLM_PROVIDER':'fake','OPENAI_MODEL':'offline-test-only'}},
            'stage':'system','dataset':self.scope['dataset_sha256']}
        self.network=patch('socket.socket.connect',side_effect=AssertionError('Network forbidden in offline test'))
        self.network.start()
    def tearDown(self):
        self.network.stop()
        # Only this newly created, resolved workspace temp directory is removed.
        self.temp.cleanup()
    def store(self):
        return SystemStore(self.run/'checkpoints/system_part1.sqlite3',self.identity,self.scope)
    def record(self):
        r=self.rich[0]
        return {'domain':r['domain'],'question':r['question'],'answer':r['reference_answer'],
            'system_answer':r['reference_answer'],'plan_intent':'legal','plan_tool':'rag',
            'n_references':1,'latency_ms':123}
    def test_frozen_word_evidence_and_quotas(self):
        receipt=v2.validate()
        self.assertEqual((receipt['questions'],receipt['word_files_verified'],receipt['gold_passages_verified']),(400,156,480))
        self.assertEqual(receipt['api_calls'],0)
        for counts in receipt['quota'].values():self.assertEqual(counts,{'direct':40,'situational':24,'multi_source':16})
        for row in self.rich:
            if row['question_type']=='multi_source':self.assertGreaterEqual(len({s['source_id'] for s in row['gold_sources']}),2)
    def test_native_csv_mapping_and_no_bom(self):
        self.assertFalse(v2.INPUT.read_bytes().startswith(b'\xef\xbb\xbf'))
        self.assertEqual(len(set(self.scope['keys'])),400)
        self.assertEqual(self.rich[0]['sample_id'],'EVAL2-HN-001')
        self.assertEqual(self.rich[-1]['sample_id'],'EVAL2-HS-080')
    def test_first20_resume_never_schedules_question21(self):
        keys=self.scope['keys']
        self.assertEqual(v2.pending_indices(keys,{},20),list(range(20)))
        self.assertEqual(v2.pending_indices(keys,dict.fromkeys(keys[:7]),20),list(range(7,20)))
        self.assertEqual(v2.pending_indices(keys,dict.fromkeys(keys[:20]),20),[])
        with self.assertRaises(ValueError):v2.pending_indices(keys,{},401)
    def test_export_contains_all_ids_response_citations_and_partial(self):
        with contextlib.closing(self.store()) as store:
            first,second=self.scope['keys'][:2]
            store.sample(first,self.record(),True)
            store.event(first,'test',0,{'type':'final','answer':self.record()['system_answer'],'references':[{'source':'offline fixture'}]})
            store.response(second,0,'signature','cached fixture',1.0)
        rows=v2.export_results(self.run)
        self.assertEqual(len(rows),400)
        self.assertEqual(rows[0]['status'],'completed')
        self.assertEqual(rows[0]['system_response'],self.rich[0]['reference_answer'])
        self.assertEqual(json.loads(rows[0]['citations_json']),[{'source':'offline fixture'}])
        self.assertEqual(rows[1]['status'],'partial')
        self.assertEqual(rows[2]['status'],'not_run')
        self.assertEqual(rows[0].get('cosine',''),'')
    def test_checkpoint_resumes_calls_steps_and_completed_rows(self):
        key=self.scope['keys'][0]
        with contextlib.closing(self.store()) as store:
            store.response(key,0,'call-sig','cached response',1.0)
            store.step(key,'retrieve',1,'step-sig',1,{'chunks':['fixture']})
            store.sample(key,self.record(),True)
        with contextlib.closing(self.store()) as resumed:
            self.assertEqual(resumed.lookup(key,0,'call-sig'),(True,'cached response'))
            self.assertEqual(resumed.step_lookup(key,'retrieve',1,'step-sig'),(True,1,{'chunks':['fixture']}))
            self.assertEqual(len(resumed.records()),1)
        altered=dict(self.scope);altered['benchmark']='wrong-version'
        with self.assertRaises(ValueError):SystemStore(self.run/'checkpoints/system_part1.sqlite3',self.identity,altered)
    def test_tampered_freeze_rejected_before_models(self):
        (self.run/'tampered.csv').write_text('modified',encoding='utf-8')
        (self.run/'freeze_manifest.json').write_text(json.dumps({'files':{'tampered.csv':'wrong-hash'}}),encoding='utf-8')
        with patch.object(v2,'DEST',self.run),self.assertRaisesRegex(ValueError,'Frozen benchmark'):
            v2.validate()
    def test_score_requires_completed_dataset(self):
        with self.assertRaisesRegex(ValueError,'Completed 0/400'):v2.score(self.run,embedder=FakeEmbedder())
        with contextlib.closing(self.store()) as store:store.sample(self.scope['keys'][0],self.record(),True)
        with self.assertRaisesRegex(ValueError,'Completed 1/400'):v2.score(self.run,embedder=FakeEmbedder())
    def test_native_metrics_plumbing_and_original_f1(self):
        with contextlib.closing(self.store()) as store:store.sample(self.scope['keys'][0],self.record(),True)
        report=v2.score(self.run,allow_partial=True,embedder=FakeEmbedder())
        text=self.rich[0]['reference_answer'].lower().split()
        expected=len(set(text))/len(text)
        self.assertAlmostEqual(report['overall']['cosine'],1.0)
        self.assertAlmostEqual(report['overall']['token_f1'],expected)
        self.assertFalse(report['full_dataset'])
        self.assertEqual((report['n_total'],report['n_scored']),(400,1))
        self.assertEqual(report['by_question_type']['multi_source']['n'],0)
        with (self.run/'system_results.csv').open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
        self.assertAlmostEqual(float(rows[0]['token_f1']),expected)
        self.assertEqual(rows[1]['token_f1'],'')
    def test_standalone_scoring_keeps_embedding_lineage_and_ignores_unused_llm(self):
        identity=copy.deepcopy(self.identity)
        identity['pipeline']={'files':{'native':'fixture'},'model_files':{'embedding':'frozen'},
            'settings':{'MODEL_EMBEDDING':'frozen-embedding','LLM_PROVIDER':'old','OPENAI_BASE_URL':'old','OPENAI_MODEL':'old'},
            'system_v2':{'freeze_sha256':v2.file_hash(v2.DEST/'freeze_manifest.json'),
                'runner_sha256':v2.file_hash(Path(v2.__file__))}}
        with contextlib.closing(self.store()) as store:
            with store.db:store.put('identity',identity)
        current=copy.deepcopy(identity['pipeline']);current.pop('system_v2')
        current['settings']['OPENAI_MODEL']='new-unused-llm'
        with patch('source.core.config.Settings',return_value=object()),patch('evaluation_tools.checkpoint_runtime.lineage',side_effect=lambda *a:copy.deepcopy(current)):
            v2.verify_scoring_lineage(self.run)
            current['model_files']['embedding']='changed'
            with self.assertRaisesRegex(ValueError,'lineage differs'):v2.verify_scoring_lineage(self.run)

if __name__=='__main__':unittest.main()

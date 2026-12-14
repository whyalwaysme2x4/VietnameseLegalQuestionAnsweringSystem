import ast
import copy
import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx
from evaluation_tools import sonnet55_original_full as suite
from evaluation_tools.parallel_runtime import ACTIVE
from source.function.utils_shared import clean_code_fence_safe, parse_raw_json


class Tests(unittest.TestCase):
    def test_native_sources_and_all_three_datasets(self):
        result = suite.native_audit()
        self.assertTrue(result['native_files_identical_except_api_and_authorized_judge_budget'])
        for name, count in suite.COUNTS.items():
            path = suite.ROOT / suite.DATA[name]
            if name == 'system':
                import csv
                with path.open(encoding='utf-8', newline='') as f:
                    rows = list(csv.DictReader(f))
            else:
                rows = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(len(rows), count)

    def test_isolated_paths_and_original_reranker_builders(self):
        with TemporaryDirectory() as tmp:
            for stage in suite.STAGES:
                folder = Path(tmp) / stage
                module = suite.module_for(stage, folder)
                path = getattr(module, 'CACHE_PATH' if stage == 'planner' else 'CACHE')
                self.assertEqual(path.parent, folder)
                if stage != 'planner':
                    factory = module._build_pipeline if stage == 'retrieval' else module._build_orchestrator
                    self.assertIn('RerankModelFinetune', factory.__code__.co_names)
                    self.assertIn('Rerank_Utils', factory.__code__.co_names)
                    self.assertNotIn('RRFOnly_Utils', factory.__code__.co_names)

    def test_observer_preserves_request_response_and_native_fence_parsing(self):
        content = '```json\n{"answer":"Đáp án từ nguồn","key":[0,2]}\n```'
        body = {'model': 'claude-sonnet-5-5', 'messages': [{'role': 'user', 'content': 'fixture'}],
                'temperature': .2, 'max_tokens': 8192, 'top_p': .6, 'stream': False}
        before = copy.deepcopy(body)
        settings = SimpleNamespace(OPENAI_BASE_URL='https://api.shopaikey.com/v1')
        response = httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': content}}]},
            request=httpx.Request('POST', settings.OPENAI_BASE_URL + '/chat/completions'))
        token = ACTIVE.set(SimpleNamespace(current='000000:fixture', ordinal=1))
        try:
            with TemporaryDirectory() as tmp, patch('httpx.post', return_value=response) as transport:
                with suite.api_observer(Path(tmp), settings):
                    result = httpx.post(settings.OPENAI_BASE_URL + '/chat/completions', json=body,
                                        headers={'Authorization': 'Bearer offline-fixture'})
                self.assertIs(result, response)
                self.assertEqual(transport.call_args.kwargs['json'], before)
                self.assertNotIn('response_format', body)
                parsed = parse_raw_json(clean_code_fence_safe(result.json()['choices'][0]['message']['content']))
                self.assertEqual(parsed, {'answer': 'Đáp án từ nguồn', 'key': [0, 2]})
                receipt = next((Path(tmp) / 'api_receipts').glob('*.json')).read_text(encoding='utf-8')
                self.assertNotIn('offline-fixture', receipt)
                self.assertTrue(json.loads(receipt)['no_schema_or_reasoning_override'])
        finally:
            ACTIVE.reset(token)

    def test_no_import_of_prior_predictions_or_schema_helper(self):
        tree = ast.parse(Path(suite.__file__).read_text(encoding='utf-8'))
        imports = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        self.assertFalse(any('structured' in (n or '') or 'sonnet_generator_compat' in (n or '') for n in imports))
        self.assertEqual(suite.COUNTS, {'planner': 1000, 'retrieval': 200, 'system': 722})

    def test_retrieval_judge_only_uses_512_with_original_prompt(self):
        from langchain_core.runnables import RunnableLambda
        with TemporaryDirectory() as tmp:
            module = suite.module_for('retrieval', Path(tmp))
            generator = SimpleNamespace(_make_model=lambda **kwargs: RunnableLambda(lambda prompt: '{"relevant":true,"reason":"fixture"}'))
            with patch.object(generator, '_make_model', wraps=generator._make_model) as factory:
                self.assertTrue(module._judge(generator, 'Câu hỏi', 'Đoạn nguồn'))
                factory.assert_called_once_with(temperature=0.0, max_tokens=512)

    def test_upgrade_preserves_only_prejudge_checkpoint_and_rejects_unrelated_change(self):
        from evaluation_tools.checkpoint_runtime import digest
        source = suite.RUN / 'retrieval/checkpoints/retrieval.sqlite3'
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / 'retrieval.sqlite3'
            old = sqlite3.connect(source.resolve().as_uri() + '?mode=ro', uri=True)
            connection = sqlite3.connect(target)
            old.backup(connection)
            old.close()
            metadata = {k: json.loads(v) for k, v in connection.execute('select key,value from meta')}
            identity = copy.deepcopy(metadata['identity'])
            identity['pipeline']['files'][suite.FILES['retrieval']] = suite.file_hash(suite.ROOT / suite.FILES['retrieval'])
            identity['pipeline']['run_policy']['runner_sha256'] = suite.file_hash(Path(suite.__file__))
            identity['pipeline']['run_policy']['retrieval_judge_max_tokens'] = 512
            before_calls = connection.execute('select * from calls').fetchall()
            before_steps = connection.execute('select * from steps').fetchall()
            connection.close()
            wrong = copy.deepcopy(identity)
            wrong['pipeline']['settings']['OPENAI_MODEL'] = 'another-model'
            with self.assertRaises(AssertionError):
                suite.upgrade_retrieval_checkpoint(target, wrong)
            suite.upgrade_retrieval_checkpoint(target, identity)
            suite.upgrade_retrieval_checkpoint(target, identity)
            connection = sqlite3.connect(target)
            self.assertEqual(connection.execute('select * from calls').fetchall(), before_calls)
            self.assertEqual(connection.execute('select * from steps').fetchall(), before_steps)
            self.assertEqual(json.loads(connection.execute("select value from meta where key='identity_hash'").fetchone()[0]), digest(identity))
            self.assertEqual(connection.execute('pragma integrity_check').fetchone()[0], 'ok')
            connection.close()

    def test_completed_planner_is_skipped_without_checkpoint_changes(self):
        path = suite.RUN / 'planner/checkpoints/planner.sqlite3'
        before = suite.file_hash(path)
        self.assertTrue(suite.stage_completed('planner'))
        self.assertEqual(suite.file_hash(path), before)


if __name__ == '__main__':
    unittest.main()

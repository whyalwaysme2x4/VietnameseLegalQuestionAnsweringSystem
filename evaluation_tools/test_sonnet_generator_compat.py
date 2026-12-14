import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx
from evaluation_tools.parallel_runtime import ACTIVE
from evaluation_tools.sonnet_generator_compat import normalize, generator_output
from source.generate.generate import Gemini_Generate
from source.generate.openai_compat import ModelResponseError


class Tests(unittest.TestCase):
    def test_only_complete_fence_preserves_answer_and_indices(self):
        value = {'answer': 'Đáp án có dấu; nguồn 0, 2.\nDòng hai.', 'key': [0, 2]}
        content = json.dumps(value, ensure_ascii=False)
        for text, mode in [(content, 'json'), ('```json\n' + content + '\n```', 'whole_json_code_fence'),
                           ('  ```JSON\n' + content + '\n```\n', 'whole_json_code_fence')]:
            actual, kind = normalize(text)
            self.assertEqual(json.loads(actual), value)
            self.assertEqual(kind, mode)
        normalize('```json\n{"answer":"Không đủ thông tin","key":[]}\n```')

    def test_never_repairs_plain_answers_wrong_fields_or_indices(self):
        for text in ['Lời giải tự do', 'prefix\n```json\n{"answer":"a","key":[]}\n```',
                     '```json\n{"0":"a","1":[0]}\n```',
                     '```json\n{"answer":"a","key":["0"]}\n```',
                     '```json\n{"answer":"a","key":[true]}\n```',
                     '```json\n{"answer":"a","key":[],"extra":1}\n```',
                     '```json\n{"answer":"a","key":[]}', None]:
            with self.subTest(text=text), self.assertRaises(ModelResponseError):
                normalize(text)

    def test_generator_only_request_preserved_and_response_metadata_retained(self):
        settings = SimpleNamespace(LLM_PROVIDER='openai', OPENAI_MODEL='claude-sonnet-5-5',
            OPENAI_BASE_URL='https://api.shopaikey.com/v1', OPENAI_API_KEY='offline-fixture', YAML_PATH='gemini_prompting.yaml')
        value = {'answer': 'Nội dung từ model', 'key': [0]}
        payload = {'model': settings.OPENAI_MODEL, 'usage': {'total_tokens': 123},
            'choices': [{'finish_reason': 'stop', 'message': {'role': 'assistant',
                'content': '```json\n' + json.dumps(value, ensure_ascii=False) + '\n```'}}]}
        original = copy.deepcopy(payload)
        response = httpx.Response(200, json=payload, request=httpx.Request('POST', settings.OPENAI_BASE_URL + '/chat/completions'))
        token = ACTIVE.set(SimpleNamespace(current='000009:fixture', ordinal=6))
        try:
            with TemporaryDirectory() as temp, patch('httpx.post', return_value=response) as transport:
                with generator_output(Path(temp), settings):
                    output = Gemini_Generate(None, settings).generate_response('Câu hỏi', {0: 'Nguồn'})
                    self.assertEqual(json.loads(output), value)
                    body = transport.call_args.kwargs['json']
                    self.assertEqual({k: body[k] for k in ['model', 'temperature', 'top_p', 'max_tokens', 'stream']},
                                     {'model': settings.OPENAI_MODEL, 'temperature': .2, 'top_p': .6, 'max_tokens': 8192, 'stream': False})
                    self.assertTrue(body['response_format']['json_schema']['strict'])
                    non_generator = {'model': settings.OPENAI_MODEL, 'messages': [{'role': 'system', 'content': 'planner fixture'}]}
                    self.assertIs(httpx.post(settings.OPENAI_BASE_URL + '/chat/completions', json=non_generator), response)
                    self.assertEqual(transport.call_args.kwargs['json'], non_generator)
                self.assertIs(httpx.post, transport)
                receipt = json.loads(next((Path(temp) / 'sonnet_compat_receipts').glob('*.json')).read_text(encoding='utf-8'))
                self.assertTrue(receipt['schema_valid'])
                self.assertEqual(receipt['normalization'], 'whole_json_code_fence')
                self.assertEqual(payload, original)
                self.assertNotIn('offline-fixture', json.dumps(receipt))
                self.assertEqual(transport.call_count, 2)
        finally:
            ACTIVE.reset(token)

    def test_truncation_and_invalid_content_are_not_retried(self):
        settings = SimpleNamespace(LLM_PROVIDER='openai', OPENAI_MODEL='claude-sonnet-5-5',
            OPENAI_BASE_URL='https://api.shopaikey.com/v1', OPENAI_API_KEY='offline-fixture', YAML_PATH='gemini_prompting.yaml')
        token = ACTIVE.set(SimpleNamespace(current='000009:fixture', ordinal=6))
        try:
            for finish, content in [('stop', 'Plain answer'), ('length', '{"answer":"truncated')]:
                response = httpx.Response(200, json={'choices': [{'finish_reason': finish, 'message': {'content': content}}]},
                    request=httpx.Request('POST', settings.OPENAI_BASE_URL + '/chat/completions'))
                with TemporaryDirectory() as temp, patch('httpx.post', return_value=response) as transport:
                    with self.assertRaises(ModelResponseError), generator_output(Path(temp), settings):
                        Gemini_Generate(None, settings).generate_response('Câu hỏi', {0: 'Nguồn'})
                    self.assertEqual(transport.call_count, 1)
        finally:
            ACTIVE.reset(token)


if __name__ == '__main__':
    unittest.main()

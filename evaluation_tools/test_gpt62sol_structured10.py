import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import httpx
from langchain_core.messages import convert_to_openai_messages
from source.function.utils_shared import load_prompt_from_yaml
from source.generate.generate import Gemini_Generate
from source.generate.openai_compat import ModelResponseError
from evaluation_tools.parallel_runtime import ACTIVE
from evaluation_tools.gpt62sol_generator_structured10 import generator_structured_output,validate_structured_content,RESPONSE_FORMAT


class Tests(unittest.TestCase):
    def settings(self):
        return SimpleNamespace(YAML_PATH='gemini_prompting.yaml',LLM_PROVIDER='openai',
            OPENAI_MODEL='gpt-6.2-sol',OPENAI_BASE_URL='https://api.shopaikey.com/v1',OPENAI_API_KEY='offline-fixture-key')

    def response(self,content,status=200):
        return httpx.Response(status,json={'choices':[{'finish_reason':'stop','message':{'content':content}}]},
            request=httpx.Request('POST','https://api.shopaikey.com/v1/chat/completions'))

    def test_generator_only_and_actual_adapter_preserves_all_other_fields(self):
        s=self.settings();g=Gemini_Generate(None,s)
        original_messages=convert_to_openai_messages(load_prompt_from_yaml(s,'response').format_messages(original_query='Câu hỏi',context='0: Nguồn'))
        token=ACTIVE.set(SimpleNamespace(current='000000:fixture',ordinal=1))
        try:
            with TemporaryDirectory() as temp,patch('httpx.post',return_value=self.response('{"answer":"Đáp án","key":[0]}')) as transport:
                with generator_structured_output(Path(temp),s):
                    self.assertEqual(g.generate_response('Câu hỏi',{0:'Nguồn'}),'{"answer":"Đáp án","key":[0]}')
                body=transport.call_args.kwargs['json']
                self.assertEqual(body,{'model':'gpt-6.2-sol','messages':original_messages,'temperature':.2,
                    'max_tokens':8192,'top_p':.6,'stream':False,'response_format':RESPONSE_FORMAT})
                self.assertIs(httpx.post,transport)
                receipt=json.loads(next((Path(temp)/'structured_receipts').glob('*.json')).read_text(encoding='utf-8'))
                self.assertTrue(receipt['schema_valid']);self.assertEqual(receipt['only_added_request_field'],'response_format')
            for budget in [800,4096,500,600]:
                body={'model':'gpt-6.2-sol','messages':[{'role':'system','content':'Other agent prompt'}],
                    'max_tokens':budget,'temperature':0,'top_p':1,'stream':False}
                before=copy.deepcopy(body)
                with TemporaryDirectory() as temp,patch('httpx.post',return_value=self.response('plain text is allowed for other agents')) as transport:
                    with generator_structured_output(Path(temp),s):
                        httpx.post('https://api.shopaikey.com/v1/chat/completions',json=body)
                    self.assertEqual(transport.call_args.kwargs['json'],before)
                    self.assertEqual(body,before)
        finally:ACTIVE.reset(token)

    def test_strict_shape_accepts_empty_sources_and_rejects_wrong_schema(self):
        for value in [{'answer':'Không đủ thông tin','key':[]},{'answer':'Đáp án','key':[0,2]}]:
            self.assertEqual(validate_structured_content(json.dumps(value)),value)
        for value in ['plain text','{"0":"answer","1":[0]}','{"answer":"a"}',
                      '{"answer":1,"key":[]}','{"answer":"a","key":[true]}',
                      '{"answer":"a","key":["0"]}','{"answer":"a","key":[],"extra":1}']:
            with self.assertRaises(ModelResponseError):validate_structured_content(value)

    def test_ignored_or_unsupported_schema_is_not_silently_retried(self):
        s=self.settings();g=Gemini_Generate(None,s)
        token=ACTIVE.set(SimpleNamespace(current='000000:fixture',ordinal=1))
        try:
            for response,exception in [(self.response('raw answer without JSON'),ModelResponseError),
                                       (self.response('{}',400),httpx.HTTPStatusError)]:
                with TemporaryDirectory() as temp,patch('httpx.post',return_value=response) as transport:
                    with self.assertRaises(exception),generator_structured_output(Path(temp),s):
                        g.generate_response('Câu hỏi',{0:'Nguồn'})
                    self.assertEqual(transport.call_count,1)
                    self.assertIn('response_format',transport.call_args.kwargs['json'])
                    self.assertIs(httpx.post,transport)
        finally:ACTIVE.reset(token)


if __name__=='__main__':unittest.main()

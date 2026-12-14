import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import httpx
from langchain_core.messages import convert_to_openai_messages
from source.generate.generate import Gemini_Generate
from source.function.utils_shared import load_prompt_from_yaml
from evaluation_tools.parallel_runtime import ACTIVE
from evaluation_tools.claude55_refusal10 import MODEL,POSITIONS,schema_wrapper,selected_scope
from evaluation_tools.original20_rerank_ab import scope_for


class Tests(unittest.TestCase):
    def test_schema_changes_only_generator_format_for_requested_model(self):
        settings=SimpleNamespace(LLM_PROVIDER='openai',OPENAI_MODEL=MODEL,
            OPENAI_BASE_URL='https://api.shopaikey.com/v1',OPENAI_API_KEY='offline-fixture',YAML_PATH='gemini_prompting.yaml')
        g=Gemini_Generate(None,settings)
        token=ACTIVE.set(SimpleNamespace(current='000009:fixture',ordinal=1))
        response=httpx.Response(200,json={'choices':[{'finish_reason':'stop','message':{'content':'{"answer":"fixture","key":[0]}'}}]},request=httpx.Request('POST',settings.OPENAI_BASE_URL+'/chat/completions'))
        try:
            with TemporaryDirectory() as tmp,patch('httpx.post',return_value=response) as transport:
                with schema_wrapper()(Path(tmp),settings):
                    g.generate_response('Câu hỏi',{0:'Nguồn'})
                    sent=transport.call_args.kwargs['json']
                    expected=convert_to_openai_messages(load_prompt_from_yaml(settings,'response').format_messages(original_query='Câu hỏi',context='0: Nguồn'))
                    self.assertEqual(sent['messages'],expected)
                    self.assertEqual({k:sent[k] for k in ['model','temperature','max_tokens','top_p']},
                                     {'model':MODEL,'temperature':0.2,'max_tokens':8192,'top_p':0.6})
                    self.assertTrue(sent['response_format']['json_schema']['strict'])
                    g._make_model(temperature=0,max_tokens=800).invoke('planner fixture')
                    self.assertNotIn('response_format',transport.call_args.kwargs['json'])
        finally:ACTIVE.reset(token)

    def test_sparse_selection_uses_ten_disjoint_single_case_scopes(self):
        rows,_=scope_for()
        scopes=[selected_scope(rows,n) for n in POSITIONS]
        self.assertEqual(POSITIONS,[10,11,13,26,35,37,41,42,43,44])
        self.assertEqual(len({s['keys'][0] for s in scopes}),10)
        for n,s in zip(POSITIONS,scopes):
            self.assertEqual((s['first'],s['last'],s['count']),(n,n,1))
            self.assertTrue(s['keys'][0].startswith(f'{n-1:06d}:'))

    def test_provider_error_receipt_contains_no_response_text_or_credentials(self):
        from evaluation_tools import claude55_refusal10 as runner
        response=httpx.Response(404,json={'error':{'message':'Model not found; fixture-private-value'}},
            request=httpx.Request('POST','https://api.shopaikey.com/v1/chat/completions'))
        token=ACTIVE.set(SimpleNamespace(current='000009:fixture',ordinal=1))
        try:
            with TemporaryDirectory() as tmp,patch.object(runner,'RUN',Path(tmp)),patch('httpx.post',return_value=response) as transport:
                with runner.capture_api_errors():
                    self.assertIs(httpx.post('https://api.shopaikey.com/v1/chat/completions',json={'model':MODEL}),response)
                receipt=next((Path(tmp)/'api_error_receipts').glob('*.json')).read_text(encoding='utf-8')
                self.assertNotIn('fixture-private-value',receipt)
                self.assertEqual(json.loads(receipt)['category'],'model_unavailable_or_no_channel')
                self.assertEqual(transport.call_count,1)
        finally:ACTIVE.reset(token)


if __name__=='__main__':unittest.main()

import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import httpx
from source.generate.openai_compat import completion_payload, completion_text, ModelResponseError
from source.generate.generate import Gemini_Generate


class Tests(unittest.TestCase):
    def settings(self, model='gemini-4-hydrogen', url='https://generativelanguage.googleapis.com/v1beta/openai/'):
        return SimpleNamespace(LLM_PROVIDER='openai', OPENAI_MODEL=model, OPENAI_BASE_URL=url,
                               OPENAI_API_KEY='offline-fixture-not-a-real-key')

    def test_only_google_judge_payloads_change(self):
        messages=[{'role':'user','content':'Câu hỏi nguyên bản'}];before=copy.deepcopy(messages)
        for purpose,budget in [('grader',500),('checker',600),(None,800),(None,4096),(None,8192)]:
            body=completion_payload(self.settings(),messages,0,budget,1,purpose)
            expected={'model':'gemini-4-hydrogen','messages':messages,'temperature':0,
                      'max_tokens':budget,'top_p':1,'stream':False}
            if purpose:expected.update(reasoning_effort='low',max_tokens=4096)
            self.assertEqual(body,expected)
        self.assertEqual(messages,before)
        for settings in [self.settings('deepseek-v4-pro','https://api.deepseek.com'),
                         self.settings('gemini-4-hydrogen','https://provider.invalid/v1')]:
            body=completion_payload(settings,messages,0,500,1,'grader')
            self.assertEqual(body['max_tokens'],500);self.assertNotIn('reasoning_effort',body)

    def test_invalid_or_truncated_responses_never_become_answers(self):
        cases=[({},'missing_choices'),({'choices':[]},'missing_choices'),
               ({'choices':[{'finish_reason':'length','message':{'role':'assistant'}}]},'truncated_output'),
               ({'choices':[{'finish_reason':'length','message':{'content':'partial'}}]},'truncated_output'),
               ({'choices':[{'finish_reason':'stop'}]},'missing_message'),
               ({'choices':[{'finish_reason':'stop','message':{'role':'assistant'}}]},'missing_or_empty_content'),
               ({'choices':[{'message':{'content':'  '}}]},'missing_or_empty_content'),
               ({'choices':[{'finish_reason':'content_filter','message':{'content':'blocked'}}]},'unsupported_finish_reason')]
        for body,reason in cases:
            with self.subTest(reason=reason),self.assertRaises(ModelResponseError) as caught:completion_text(body)
            self.assertEqual(caught.exception.reason,reason)
        value='  {"answer":"Tiếng Việt"}\n'
        self.assertEqual(completion_text({'choices':[{'finish_reason':'stop','message':{'content':value}}]}),value)

    def test_actual_adapter_adds_policy_and_propagates_bad_response(self):
        settings=self.settings();generator=Gemini_Generate(None,settings)
        model=generator._make_model(temperature=0,max_tokens=500,purpose='grader')
        request=httpx.Request('POST',settings.OPENAI_BASE_URL+'chat/completions')
        with patch('httpx.post',return_value=httpx.Response(200,json={'choices':[{'finish_reason':'stop','message':{'content':'{}'}}]},request=request)) as post:
            self.assertEqual(model.invoke('Original prompt'),'{}')
            sent=post.call_args.kwargs['json']
            self.assertEqual(sent['max_tokens'],4096);self.assertEqual(sent['reasoning_effort'],'low')
            self.assertEqual(sent['messages'],[{'role':'user','content':'Original prompt'}])
            self.assertEqual(post.call_count,1)
        with patch('httpx.post',return_value=httpx.Response(200,json={'choices':[{'finish_reason':'length','message':{'role':'assistant'}}]},request=request)) as post:
            with self.assertRaises(ModelResponseError):model.invoke('Original prompt')
            self.assertEqual(post.call_count,1)
        with patch('httpx.post',return_value=httpx.Response(200,text='not json',request=request)):
            with self.assertRaises(ModelResponseError) as caught:model.invoke('Original prompt')
            self.assertEqual(caught.exception.reason,'invalid_json')

    def test_truncation_stays_incomplete_and_resume_reuses_successful_calls(self):
        import threading
        from evaluation_tools.checkpoint_runtime import digest, file_hash
        from evaluation_tools.parallel_runtime import dispatch
        from evaluation_tools.system_runtime import SharedSystemPipeline, SystemStore, SystemExecution
        from evaluation_tools.test_parallel_runtime import UnpacedGate
        from evaluation_tools.test_system_runtime import Tests as Fixture
        fixture=Fixture('runTest');fixture.setUp()
        store=None;gate=None
        try:
            module=fixture.module();folder=module.CACHE.parent
            scope={'first':1,'last':1,'count':1,'full_total':722,
                   'keys':['000000:'+digest(fixture.rows[0])]}
            identity={'fixture':'response-validation'}
            store=SystemStore(folder/'checkpoints/system_part1.sqlite3',
                              {'pipeline':identity,'stage':'system','dataset':file_hash(fixture.dataset)},scope)
            pipeline=SharedSystemPipeline(fixture.build());module._build_orchestrator=pipeline.clone
            def truncated(url,**kwargs):
                if kwargs['json']['max_tokens']==500:
                    return httpx.Response(200,json={'choices':[{'finish_reason':'length','message':{'role':'assistant'}}]},request=httpx.Request('POST',url))
                return fixture.server.post(url,**kwargs)
            for attempt,transport in enumerate([truncated,fixture.server.post]):
                gate=UnpacedGate(folder/f'gate{attempt}.sqlite3',initial=1,maximum=1,cooldown=0)
                engine=SystemExecution(folder,'system',module,identity,store=store,scope=scope,
                                       gate=gate,export_lock=threading.RLock(),stop_on_quota=True)
                with patch('httpx.post',transport),dispatch(Gemini_Generate,gate):
                    engine.predict(Gemini_Generate,indices=[0])
                self.assertEqual(len(store.records()),attempt)
                if attempt==0:
                    self.assertTrue(gate.halted.is_set())
                    with self.assertRaises(RuntimeError):engine.score_part()
                gate.close();gate=None
            self.assertEqual(fixture.server.counts[800],1)
            self.assertEqual(fixture.server.counts[4096],1)
            self.assertEqual(len(store.records()),1)
        finally:
            if gate is not None:gate.close()
            if store is not None:store.close()
            fixture.tearDown()


if __name__=='__main__':unittest.main()

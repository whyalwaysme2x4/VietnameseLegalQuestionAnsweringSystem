import copy
import unittest
from unittest.mock import patch
from langchain_core.prompts import ChatPromptTemplate
from source.agent.grader import SYSTEM_PROMPT as GRADER
from source.agent.hallucination_checker import SYSTEM_PROMPT as CHECKER
from evaluation_tools.deepseek_judges_no_thinking5 import judge_thinking_override


class Tests(unittest.TestCase):
    def body(self, prompt, budget):
        messages = ChatPromptTemplate.from_messages([('system', prompt), ('human', 'Test')]).format_messages()
        return {'model': 'deepseek-v4-pro', 'max_tokens': budget, 'temperature': 0,
                'top_p': 1, 'stream': False,
                'messages': [{'role': m.type if m.type == 'system' else 'user', 'content': m.content} for m in messages]}

    def test_only_two_exact_prompts_change_and_inputs_are_preserved(self):
        import httpx
        for prompt, budget in [(GRADER, 500), (CHECKER, 600), ('Unrelated agent', 500), ('Generator', 8192)]:
            body = self.body(prompt, budget)
            before = copy.deepcopy(body)
            with patch('httpx.post', return_value='ok') as transport:
                with judge_thinking_override():
                    self.assertEqual(httpx.post('https://api.deepseek.com/chat/completions', json=body), 'ok')
                sent = transport.call_args.kwargs['json']
                expected = {**before, 'thinking': {'type': 'disabled'}} if prompt in (GRADER, CHECKER) else before
                self.assertEqual(sent, expected)
                self.assertEqual(body, before)
                self.assertIs(httpx.post, transport)

    def test_unexpected_budget_fails_before_network_and_restores_patch(self):
        import httpx
        with patch('httpx.post') as transport:
            with self.assertRaises(AssertionError), judge_thinking_override():
                httpx.post('https://api.deepseek.com/chat/completions', json=self.body(GRADER, 501))
            transport.assert_not_called()
            self.assertIs(httpx.post, transport)


if __name__ == '__main__':
    unittest.main()

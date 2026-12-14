import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import httpx
from evaluation_tools.gpt62sol_low_first3 import low_reasoning
from evaluation_tools.parallel_runtime import ACTIVE


class Tests(unittest.TestCase):
    def test_low_is_only_added_field_for_all_roles_and_wrapper_is_restored(self):
        token=ACTIVE.set(SimpleNamespace(current='000001:fixture',ordinal=1))
        try:
            with TemporaryDirectory() as temp:
                folder=Path(temp)
                for budget in [800,4096,500,8192,600]:
                    original={'model':'gpt-6.2-sol','messages':[{'role':'user','content':'Nguyên văn câu hỏi'}],
                              'temperature':.2 if budget==8192 else 0,'top_p':.6 if budget==8192 else 1,
                              'max_tokens':budget,'stream':False}
                    before=copy.deepcopy(original)
                    with patch('httpx.post',return_value='unchanged-response') as transport:
                        with low_reasoning(folder):
                            value=httpx.post('https://api.shopaikey.com/v1/chat/completions',json=original,timeout=600)
                        self.assertIs(httpx.post,transport)
                        self.assertEqual(value,'unchanged-response')
                        self.assertEqual(transport.call_args.kwargs['json'],{**before,'reasoning_effort':'low'})
                        self.assertEqual(transport.call_args.kwargs['timeout'],600)
                        self.assertEqual(original,before)
                        receipt=json.loads(next((folder/'reasoning_policy_receipts').glob('*.json')).read_text())
                        self.assertTrue(receipt['original_prompt_and_sampling_and_budgets_preserved'])
        finally:ACTIVE.reset(token)

    def test_wrong_model_is_rejected_before_network(self):
        token=ACTIVE.set(SimpleNamespace(current='000001:fixture',ordinal=1))
        try:
            with TemporaryDirectory() as temp,patch('httpx.post') as transport:
                with self.assertRaises(AssertionError),low_reasoning(Path(temp)):
                    httpx.post('https://api.shopaikey.com/v1/chat/completions',json={'model':'gpt-6-sol'})
                transport.assert_not_called()
                self.assertIs(httpx.post,transport)
        finally:ACTIVE.reset(token)


if __name__=='__main__':unittest.main()

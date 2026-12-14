"""Offline transport tests: no model imports, network calls, or credentials."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, call

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from source.generate.openai_compat import ModelResponseError, request_completion


def response(content, finish_reason='stop'):
    result = Mock()
    result.json.return_value = {
        'choices': [{'finish_reason': finish_reason,
                     'message': {'content': content}}]
    }
    return result


class EmptyContentRetryTests(unittest.TestCase):
    def run_request(self, post, sleep):
        return request_completion(
            post, url='https://example.invalid/chat/completions',
            headers={}, payload={'messages': [], 'max_tokens': 500},
            purpose='grader', sleep=sleep,
        )

    def test_success_is_never_resampled(self):
        post, sleep = Mock(return_value=response('answer')), Mock()
        self.assertEqual(self.run_request(post, sleep), 'answer')
        self.assertEqual(post.call_count, 1)
        sleep.assert_not_called()

    def test_empty_then_success_reuses_identical_request(self):
        post = Mock(side_effect=[response(None), response(' '), response('answer')])
        sleep = Mock()
        self.assertEqual(self.run_request(post, sleep), 'answer')
        self.assertEqual(post.call_count, 3)
        self.assertTrue(all(c == post.call_args_list[0] for c in post.call_args_list))
        self.assertEqual(sleep.call_args_list, [call(2), call(4)])

    def test_repeated_empty_stops_after_three(self):
        post, sleep = Mock(return_value=response('')), Mock()
        with self.assertRaises(ModelResponseError) as error:
            self.run_request(post, sleep)
        self.assertEqual(error.exception.reason, 'missing_or_empty_content')
        self.assertEqual(post.call_count, 3)
        self.assertEqual(sleep.call_count, 2)

    def test_truncation_is_not_retried_or_accepted(self):
        post, sleep = Mock(return_value=response('partial', 'length')), Mock()
        with self.assertRaises(ModelResponseError) as error:
            self.run_request(post, sleep)
        self.assertEqual(error.exception.reason, 'truncated_output')
        self.assertEqual(post.call_count, 1)
        sleep.assert_not_called()

    def test_http_failure_is_not_swallowed_or_retried(self):
        result = response('')
        result.raise_for_status.side_effect = RuntimeError('HTTP failure')
        post, sleep = Mock(return_value=result), Mock()
        with self.assertRaisesRegex(RuntimeError, 'HTTP failure'):
            self.run_request(post, sleep)
        self.assertEqual(post.call_count, 1)
        sleep.assert_not_called()

    def test_invalid_json_is_controlled_without_retry(self):
        result = response('')
        result.json.side_effect = ValueError('invalid body')
        post, sleep = Mock(return_value=result), Mock()
        with self.assertRaises(ModelResponseError) as error:
            self.run_request(post, sleep)
        self.assertEqual(error.exception.reason, 'invalid_json')
        self.assertEqual(post.call_count, 1)
        sleep.assert_not_called()


if __name__ == '__main__':
    unittest.main()

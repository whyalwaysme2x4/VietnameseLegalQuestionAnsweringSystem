"""Provider compatibility at the API boundary; no prompt or scoring changes."""

import logging
import time


logger = logging.getLogger(__name__)


class ModelResponseError(RuntimeError):
    """Controlled failure containing no provider response text or credentials."""
    def __init__(self, reason):
        self.reason = reason
        super().__init__('Model response rejected: ' + reason)


def completion_payload(settings, messages, temperature, max_tokens, top_p, purpose=None):
    body = {'model': settings.OPENAI_MODEL, 'messages': messages,
            'temperature': temperature, 'max_tokens': max_tokens,
            'top_p': top_p, 'stream': False}
    # The original 500/600 budgets remain in the agent code. Only the Google
    # Hydrogen transport needs extra room for its mandatory thinking tokens.
    if (settings.OPENAI_BASE_URL.rstrip('/') == 'https://generativelanguage.googleapis.com/v1beta/openai'
            and settings.OPENAI_MODEL == 'gemini-4-hydrogen'
            and purpose in ('grader', 'checker')):
        body.update(reasoning_effort='low', max_tokens=4096)
    return body


def completion_text(body):
    if not isinstance(body, dict):
        raise ModelResponseError('invalid_body')
    choices = body.get('choices')
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ModelResponseError('missing_choices')
    choice = choices[0]
    if choice.get('finish_reason') == 'length':
        raise ModelResponseError('truncated_output')
    if choice.get('finish_reason') not in (None, 'stop'):
        raise ModelResponseError('unsupported_finish_reason')
    message = choice.get('message')
    if not isinstance(message, dict):
        raise ModelResponseError('missing_message')
    content = message.get('content')
    if not isinstance(content, str) or not content.strip():
        raise ModelResponseError('missing_or_empty_content')
    return content


def request_completion(post, *, url, headers, payload, timeout=600.0,
                       purpose=None, sleep=time.sleep):
    """Retry empty provider content only; keep the exact request unchanged.

    Three attempts total, with bounded waits. Never log prompts, credentials,
    provider response text, or reasoning. Other failures retain their behavior.
    """
    for attempt in range(1, 4):
        response = post(url, headers=headers, json=payload, timeout=timeout)
        response.raise_for_status()
        try:
            body = response.json()
        except ValueError:
            raise ModelResponseError('invalid_json') from None
        try:
            return completion_text(body)
        except ModelResponseError as error:
            if error.reason != 'missing_or_empty_content':
                raise
            logger.warning(
                'LLM empty content: purpose=%s attempt=%d/3 retry=%s',
                purpose or 'unspecified', attempt, attempt < 3,
            )
            if attempt == 3:
                raise
            sleep(2 * attempt)

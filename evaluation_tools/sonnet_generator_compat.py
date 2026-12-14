"""Generator-only formatting compatibility, without repairing answer semantics."""
import contextlib
import copy
import json
import re
import uuid

from evaluation_tools.checkpoint_runtime import atomic_json, digest
from evaluation_tools.parallel_runtime import ACTIVE
from evaluation_tools.gpt62sol_generator_structured10 import RESPONSE_FORMAT, validate_structured_content
from source.generate.openai_compat import ModelResponseError


def normalize(content):
    """Allow one complete JSON fence; never infer fields or citation indices."""
    mode = 'json'
    candidate = content
    if isinstance(content, str):
        fence = re.fullmatch(r'\s*```(?:json)?\s*\n([\s\S]*?)\n```\s*', content, re.IGNORECASE)
        if fence:
            candidate, mode = fence.group(1), 'whole_json_code_fence'
    value = validate_structured_content(candidate)
    return json.dumps(value, ensure_ascii=False), mode


@contextlib.contextmanager
def generator_output(run, settings):
    import httpx
    from source.function.utils_shared import load_prompt_from_yaml
    expected = load_prompt_from_yaml(settings, 'response').format_messages(original_query='', context='')[0].content
    original = httpx.post

    def post(*args, **kwargs):
        body = kwargs.get('json') or {}
        messages = body.get('messages') or []
        if not messages or messages[0].get('role') != 'system' or messages[0].get('content') != expected:
            return original(*args, **kwargs)
        execution = ACTIVE.get()
        assert execution and execution.current
        assert args and str(args[0]) == settings.OPENAI_BASE_URL.rstrip('/') + '/chat/completions'
        assert body.get('model') == 'claude-sonnet-5-5' and body.get('max_tokens') == 8192
        assert not any(k in body for k in ['response_format', 'thinking', 'reasoning_effort'])
        modified = {**body, 'response_format': copy.deepcopy(RESPONSE_FORMAT)}
        receipt = {'sample_key': execution.current, 'ordinal': execution.ordinal - 1,
                   'prompt_and_other_parameters_preserved': True, 'strict': True,
                   'original_body_sha256': digest(body), 'sent_body_sha256': digest(modified)}
        path = run / 'sonnet_compat_receipts' / f'{execution.current[:6]}_{execution.ordinal-1:02d}_{uuid.uuid4().hex}.json'
        try:
            response = original(*args, **{**kwargs, 'json': modified})
            receipt['http_status'] = response.status_code
            if response.status_code >= 400:
                return response
            try:
                payload = response.json()
                choice = payload['choices'][0]
                message = choice['message']
            except (ValueError, KeyError, IndexError, TypeError):
                raise ModelResponseError('structured_invalid_api_response') from None
            if message.get('refusal'):
                raise ModelResponseError('structured_api_refusal')
            if choice.get('finish_reason') not in (None, 'stop'):
                return response  # The existing adapter rejects truncation, etc.
            content = message.get('content')
            receipt.update(raw_content_type=type(content).__name__,
                           raw_content_characters=len(content) if isinstance(content, str) else None,
                           raw_content_sha256=digest(content))
            normalized, mode = normalize(content)
            receipt.update(schema_valid=True, normalization=mode,
                           normalized_content_sha256=digest(normalized))
            if mode == 'json':
                return response
            converted = copy.deepcopy(payload)
            converted['choices'][0]['message']['content'] = normalized
            # Retain response headers/status/usage/model; re-encode to avoid stale
            # Content-Length/Content-Encoding in the synthetic decoded response.
            headers = {k: v for k, v in response.headers.items()
                       if k.lower() not in ('content-length', 'content-encoding', 'transfer-encoding')}
            return httpx.Response(response.status_code, json=converted, headers=headers, request=response.request)
        except BaseException as exc:
            receipt['failure_class'] = type(exc).__name__
            if isinstance(exc, ModelResponseError):
                receipt['failure_reason'] = exc.reason
            raise
        finally:
            atomic_json(path, receipt)

    httpx.post = post
    try:
        yield
    finally:
        httpx.post = original

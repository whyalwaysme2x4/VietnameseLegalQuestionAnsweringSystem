"""Transport-only entrypoint; preserve the original runner/checkpoint identity."""
from functools import partial
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation_tools import gpt62sol_structured_remaining212 as runner
from evaluation_tools.api_connection_retry import ConnectionRetry, DELAYS
from evaluation_tools.checkpoint_runtime import atomic_json, file_hash
from evaluation_tools.parallel_runtime import dispatch


def main():
    policy = {'schema': 1, 'scope': 'connection_establishment_only',
              'retry_classes': ['ConnectTimeout', 'ConnectError'],
              'maximum_retries': len(DELAYS), 'delays_seconds': list(DELAYS),
              'each_attempt_rate_limited': True, 'maximum_in_flight': 1,
              'request_payload_unchanged': True, 'automatic_process_restart': False,
              'helpers_sha256': {name: file_hash(ROOT/'evaluation_tools'/name) for name in
                  ('api_connection_retry.py', 'parallel_runtime.py', 'gpt62sol_remaining212_retry.py')},
              'checkpoint_compatibility': 'Original source/data/model/runner identity checked unchanged; transport policy stored separately'}
    path = runner.RUN/'transport_retry_policy.json'
    if path.exists():
        assert json.loads(path.read_text(encoding='utf-8')) == policy, 'Transport retry policy changed; inspect before resuming'
    else:
        atomic_json(path, policy)
    runner.dispatch = partial(dispatch, retry_policy=ConnectionRetry(runner.RUN))
    runner.main()


if __name__ == '__main__':
    main()

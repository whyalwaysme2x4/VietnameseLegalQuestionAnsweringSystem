"""Bounded connection-establishment retries; no payload or model changes."""
from datetime import datetime, timezone
import time
import uuid

import httpx

from evaluation_tools.checkpoint_runtime import atomic_json

DELAYS = (5, 10, 20, 40, 60)


class ConnectionRetry:
    def __init__(self, run, *, sleeper=time.sleep, clock=time.monotonic):
        self.run, self.sleeper, self.clock = run, sleeper, clock

    def permits(self, exception, retry_index):
        return isinstance(exception, (httpx.ConnectTimeout, httpx.ConnectError)) and retry_index < len(DELAYS)

    def record(self, execution, state, retry_index, **extra):
        value = {'state': state, 'sample_key': execution.current,
                 'ordinal': execution.ordinal-1, 'retry_number': retry_index,
                 'maximum_retries': len(DELAYS), 'payload_unchanged': True,
                 'updated_utc': datetime.now(timezone.utc).isoformat(), **extra}
        atomic_json(self.run/'retry_events'/f'{time.time_ns()}_{uuid.uuid4().hex}.json', value)
        atomic_json(self.run/'retry_status.json', value)
        return value

    def wait(self, execution, error_kind, retry_index):
        delay = DELAYS[retry_index]
        self.record(execution, 'waiting_to_retry', retry_index+1,
                    error_kind=error_kind, wait_seconds=delay)
        print(f'[api-retry] question={int(execution.current.split(":")[0])+1} '
              f'call={execution.ordinal-1} {error_kind}; retry={retry_index+1}/{len(DELAYS)} '
              f'wait={delay}s', flush=True)
        deadline = self.clock()+delay
        while True:
            execution.guard_pause()
            remaining = deadline-self.clock()
            if remaining <= 0:
                break
            self.sleeper(min(0.25, remaining))
        self.record(execution, 'retry_ready', retry_index+1, error_kind=error_kind)

    def recovered(self, execution, retry_index):
        self.record(execution, 'recovered', retry_index)
        print(f'[api-retry] recovered after {retry_index} retries', flush=True)

    def failed(self, execution, error_kind, retry_index):
        self.record(execution, 'stopped', retry_index, error_kind=error_kind)

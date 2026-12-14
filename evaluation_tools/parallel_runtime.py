"""Concurrency at native sample boundaries; no changes to evaluation semantics.

One coordinator owns both stages, one retrieval pipeline, thread-local native
modules, context-local model calls, synchronized durable stores, and a single
paced network gate. Original prompts/model arguments/scorers are forwarded.
"""
from __future__ import annotations

from collections import deque
import contextlib
from contextvars import ContextVar
import functools
import importlib.util
import json
from pathlib import Path
import sqlite3
import threading
import time
import uuid

from evaluation_tools.checkpoint_runtime import (
    ApiPause, Execution, Store, atomic_json, digest, pause_reason,
)


ACTIVE = ContextVar("legalqa_checkpoint_execution", default=None)


class RunnerStopped(BaseException):
    """Do not turn an operator/infrastructure stop into native predictions."""


class LockedConnection:
    def __init__(self, db, lock):
        self.db, self.lock = db, lock

    def __enter__(self):
        self.lock.acquire()
        try:
            self.db.__enter__()
            return self
        except BaseException:
            self.lock.release()
            raise

    def __exit__(self, *args):
        try:
            return self.db.__exit__(*args)
        finally:
            self.lock.release()

    def __getattr__(self, name):
        return getattr(self.db, name)


def synchronized(method):
    @functools.wraps(method)
    def wrapped(self, *args, **kwargs):
        with self.lock:
            return method(self, *args, **kwargs)
    return wrapped


class SharedStore(Store):
    """A single stage connection; transactions AND reads use the same RLock."""
    def __init__(self, path, identity):
        self.lock = threading.RLock()
        super().__init__(path, identity, allow_threads=True)
        self.db = LockedConnection(self.db, self.lock)

    @synchronized
    def put(self, key, value):
        if key == "partial_replay_samples":
            value = sorted(set(super().get(key, [])) | set(value))
        return super().put(key, value)


for _name in ("get", "phase", "records", "sample", "lookup", "step_lookup",
              "step", "response", "error", "close"):
    setattr(SharedStore, _name, synchronized(getattr(Store, _name)))


class NetworkGate:
    """FIFO dispatch, 32 RPM pacing, rolling 35/60 ceiling, bounded in-flight.

The ledger contains no request bodies, headers, URLs, keys or response text.
Requests are counted before send, including failures and opt-in retries.
"""
    def __init__(self, path, *, target=32, ceiling=35, initial=8, maximum=16,
                 cooldown=65, clock=time.monotonic, wall=time.time):
        if not 30 <= target <= ceiling <= 35:
            raise ValueError("Require 30 <= target <= ceiling <= 35 RPM")
        if not 1 <= initial <= maximum <= 16 or cooldown < 0:
            raise ValueError("Invalid in-flight bounds/cooldown")
        self.clock, self.wall = clock, wall
        self.target, self.ceiling, self.maximum = target, ceiling, maximum
        self.capacity = initial
        self.cv = threading.Condition(threading.RLock())
        self.waiters = deque()
        self.active = 0
        self.halted = threading.Event()
        self.reason = None
        self.memory_wait = None
        self.started = clock()
        self.next_send = self.started + cooldown
        self.last_adjustment = self.started
        self.durations = deque(maxlen=40)
        self.sent = deque()
        self.db = sqlite3.connect(path, timeout=30, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS network_attempts (
            id INTEGER PRIMARY KEY, dispatched REAL, stage TEXT, sample TEXT,
            ordinal INTEGER, ended REAL, http_status INTEGER, error_kind TEXT)""")
        # Retain recent sends across restart; cooldown also protects calls sent
        # by the old runner before a ledger existed. Conservative on clock drift.
        now = wall()
        for (stamp,) in self.db.execute("SELECT dispatched FROM network_attempts WHERE dispatched>? ORDER BY id", (now - 60,)):
            self.sent.append(clock() - max(0, now - stamp))

    def stop(self, reason):
        with self.cv:
            if not self.halted.is_set():
                self.reason = reason
            self.halted.set()
            self.cv.notify_all()

    def delay(self, now):
        while self.sent and now - self.sent[0] >= 60:
            self.sent.popleft()
        rolling = self.sent[0] + 60 - now if len(self.sent) >= self.ceiling else 0
        return max(0, self.next_send - now, rolling)

    def acquire(self, execution):
        ticket = object()
        with self.cv:
            self.waiters.append(ticket)
            try:
                while True:
                    execution.guard_pause()
                    if self.halted.is_set():
                        raise RunnerStopped(self.reason)
                    now = self.clock()
                    delay = self.delay(now)
                    if self.waiters[0] is ticket and self.active < self.capacity and delay <= 0:
                        self.waiters.popleft()
                        # A stall never accumulates burst credits.
                        self.sent.append(now)
                        self.next_send = now + 60 / self.target
                        with self.db:
                            cursor = self.db.execute("INSERT INTO network_attempts(dispatched,stage,sample,ordinal) VALUES (?,?,?,?)",
                                (self.wall(), execution.stage, execution.current, execution.ordinal - 1))
                        self.active += 1
                        self.cv.notify_all()
                        return cursor.lastrowid, now
                    self.cv.wait(timeout=min(0.25, delay) if delay > 0 else 0.25)
            finally:
                if ticket in self.waiters:
                    self.waiters.remove(ticket)
                    self.cv.notify_all()

    def release(self, token, *, status=None, error=None):
        attempt, start = token
        with self.cv:
            duration = self.clock() - start
            with self.db:
                self.db.execute("UPDATE network_attempts SET ended=?,http_status=?,error_kind=? WHERE id=?",
                    (self.wall(), status, error, attempt))
            self.active -= 1
            if error is None and status is not None and status < 400:
                self.durations.append(duration)
            # Grow slowly only when measured service time requires it. This
            # controls occupancy, never the 32 RPM dispatch rate.
            if self.durations and self.clock() - self.last_adjustment >= 30:
                import math
                required = math.ceil(sum(self.durations) / len(self.durations) * self.target / 60) + 1
                if required > self.capacity:
                    self.capacity = min(self.capacity + 1, self.maximum)
                self.last_adjustment = self.clock()
            self.cv.notify_all()

    def snapshot(self):
        with self.cv:
            self.delay(self.clock())
            return {"target_rpm": self.target, "ceiling_per_60s": self.ceiling,
                    "dispatched_last_60s": len(self.sent), "in_flight": self.active,
                    "in_flight_limit": self.capacity, "maximum_in_flight": self.maximum,
                    "waiting": len(self.waiters), "stopped": self.halted.is_set(),
                    "stop_reason": self.reason,
                    "retrieval_memory_wait": self.memory_wait,
                    "cooldown_or_spacing_seconds": max(0, self.next_send - self.clock())}

    def close(self):
        with self.cv:
            if self.active:
                raise RuntimeError("Cannot close the gate with requests in flight")
            self.db.close()


def available_memory():
    import os
    if os.name == "nt":
        import ctypes
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in ("physical", "available_physical",
                "commit", "available_commit", "virtual", "available_virtual", "extended")]
        state = MemoryStatus()
        state.length = ctypes.sizeof(state)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            raise RuntimeError("Cannot inspect available Windows memory")
        return {"physical_gib": state.available_physical / 1024**3,
                "commit_gib": state.available_commit / 1024**3}
    import psutil
    memory, swap = psutil.virtual_memory(), psutil.swap_memory()
    return {"physical_gib": memory.available / 1024**3,
            "commit_gib": (memory.available + swap.free) / 1024**3}


class ConcurrentExecution(Execution):
    def __init__(self, *args, gate, export_lock, **kwargs):
        self.gate, self.export_lock = gate, export_lock
        super().__init__(*args, **kwargs)

    def guard_pause(self):
        super().guard_pause()
        if self.gate.halted.is_set():
            raise RunnerStopped(self.gate.reason)

    def pause(self, info, ordinal, record=True):
        self.gate.stop(info["reason"])
        return super().pause(info, ordinal, record)

    @contextlib.contextmanager
    def calls(self, generator_class):
        token = ACTIVE.set(self)
        try:
            yield
        finally:
            ACTIVE.reset(token)

    @contextlib.contextmanager
    def observe_quota(self, ordinal):
        # One global dispatcher owns httpx.post for the entire coordinator.
        try:
            yield
        except Exception:
            self.gate.stop("model_call_error")
            raise

    def export(self):
        with self.export_lock:
            return super().export()

    def close(self):
        # Coordinator owns the stage store, not individual workers.
        pass


@contextlib.contextmanager
def dispatch(generator_class, gate, *, retry_policy=None):
    import httpx
    original_factory, original_post = generator_class._make_model, httpx.post

    def factory(instance, *args, **kwargs):
        execution = ACTIVE.get()
        if execution is None:
            raise RuntimeError("Model factory outside an isolated evaluation worker")
        try:
            return execution.model_factory(original_factory)(instance, *args, **kwargs)
        except Exception:
            gate.stop("model_factory_error")
            raise

    def post(*args, **kwargs):
        execution = ACTIVE.get()
        if execution is None:
            raise RuntimeError("Unaccounted HTTP POST outside an evaluation worker")
        retry_index = 0
        while True:
            token = gate.acquire(execution)
            response, kind, retry_failure = None, None, None
            try:
                response = original_post(*args, **kwargs)
                info = pause_reason(response=response)
                if info:
                    execution.pause(info, execution.ordinal - 1)
                if response.status_code >= 400:
                    gate.stop("api_http_error")
                if retry_policy is not None and retry_index and response.status_code < 400:
                    retry_policy.recovered(execution, retry_index)
                return response
            except BaseException as exc:
                kind = type(exc).__name__
                if retry_policy is not None and retry_policy.permits(exc, retry_index):
                    retry_failure = kind
                else:
                    gate.stop("api_or_transport_error" if not isinstance(exc, ApiPause) else exc.reason)
                    if retry_policy is not None:
                        retry_policy.failed(execution, kind, retry_index)
                    raise
            finally:
                # Every physical attempt, including retries, is accounted for;
                # release the single in-flight slot before waiting for backoff.
                gate.release(token, status=getattr(response, "status_code", None), error=kind)
            retry_policy.wait(execution, retry_failure, retry_index)
            retry_index += 1

    generator_class._make_model, httpx.post = factory, post
    try:
        yield
    finally:
        generator_class._make_model, httpx.post = original_factory, original_post


def load_module(root, run, stage):
    files = {"planner": "Agentic_RAG/eval/eval_planner.py",
             "retrieval": "Eval_Retrieval/eval_retrieval_llm_judge.py",
             "system": "Eval_System/eval_system.py"}
    spec = importlib.util.spec_from_file_location("parallel_" + stage + "_" + uuid.uuid4().hex,
                                               Path(root) / "source_research" / files[stage])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if stage == "planner":
        module.CACHE_PATH = Path(run) / "planner_eval_predictions.json"
        module.REPORT_PATH = Path(run) / "planner_eval_report.json"
    elif stage == "retrieval":
        module.CACHE = Path(run) / "retrieval_judge_predictions.json"
        module.REPORT = Path(run) / "retrieval_judge_report.json"
    else:
        module.CACHE = Path(run) / "eval_system_predictions.csv"
        module.REPORT = Path(run) / "eval_system_report.json"
    return module


def shared_store(run, stage, module, identity):
    from evaluation_tools.checkpoint_runtime import ATTRS, file_hash
    dataset = Path(getattr(module, ATTRS[stage][0]))
    return SharedStore(Path(run) / "checkpoints" / (stage + ".sqlite3"),
                       {"pipeline": identity, "stage": stage, "dataset": file_hash(dataset)})


def backup_checkpoints(run, label):
    from datetime import datetime, timezone
    run = Path(run)
    folder = run / (label + "_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"))
    folder.mkdir()
    for stage in ("planner", "retrieval", "system", "system_part1", "system_part2", "system_part3", "api_dispatch"):
        path = run / "checkpoints" / (stage + ".sqlite3")
        if not path.exists():
            continue
        with contextlib.closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as source:
            with contextlib.closing(sqlite3.connect(folder / path.name)) as target:
                source.backup(target)
                if target.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise RuntimeError("Backup failed integrity check")
    return folder

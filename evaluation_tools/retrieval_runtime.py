"""Share one unchanged native retrieval pipeline across independent samples.

Expansion and judge HTTP calls can overlap. All local retrieval work after
expansion is serialized, including PyVi, embedding, Qdrant, RRF and reranker.
The native helper still executes its original code and original arguments.
"""
from __future__ import annotations

import contextlib
import functools
import threading
import time

from evaluation_tools.parallel_runtime import ACTIVE


class GeneratorView:
    def __init__(self, owner, generator):
        self.owner, self.generator = owner, generator

    def __getattr__(self, name):
        return getattr(self.generator, name)

    def generate_query(self, *args, **kwargs):
        if not getattr(self.owner.local, "inside", False):
            raise RuntimeError("Expansion must be inside the original retrieval helper")
        # Original expansion prompt/parameters/parser, outside the local lock.
        queries = self.generator.generate_query(*args, **kwargs)
        execution = ACTIVE.get()
        if execution is None:
            raise RuntimeError("Shared retrieval outside checkpoint context")
        with self.owner.stats_lock:
            self.owner.local_waiters += 1
        try:
            while not self.owner.local_lock.acquire(timeout=0.25):
                execution.guard_pause()
            self.owner.local.acquired = True
            execution.guard_pause()
            with self.owner.stats_lock:
                self.owner.local_active += 1
            self.owner.local.counted = True
            self.owner.local.started = time.perf_counter()
            return queries
        finally:
            with self.owner.stats_lock:
                self.owner.local_waiters -= 1


class SharedRetrievalPipeline:
    def __init__(self, pipeline):
        settings, generator, search, rerank = pipeline
        self.raw = pipeline
        self.parts = (settings, GeneratorView(self, generator), search, rerank)
        self.local = threading.local()
        self.local_lock = threading.Lock()
        self.stats_lock = threading.Lock()
        self.local_active = self.local_waiters = self.local_completed = 0
        self.local_seconds = 0.0

    def retrieve(self, function, *args, **kwargs):
        if getattr(self.local, "inside", False):
            raise RuntimeError("Nested retrieval helpers are not supported")
        self.local.inside, self.local.acquired, self.local.counted = True, False, False
        try:
            return function(*args, **kwargs)
        finally:
            if self.local.acquired:
                if self.local.counted:
                    with self.stats_lock:
                        self.local_active -= 1
                        self.local_completed += 1
                        self.local_seconds += time.perf_counter() - self.local.started
                self.local_lock.release()
            self.local.inside, self.local.acquired, self.local.counted = False, False, False

    @contextlib.contextmanager
    def bind(self, module):
        original_build, original_retrieve = module._build_pipeline, module._retrieve_top5

        @functools.wraps(original_retrieve)
        def retrieve(*args, **kwargs):
            return self.retrieve(original_retrieve, *args, **kwargs)

        module._build_pipeline = lambda: self.parts
        module._retrieve_top5 = retrieve
        try:
            yield
        finally:
            module._build_pipeline, module._retrieve_top5 = original_build, original_retrieve

    def snapshot(self):
        with self.stats_lock:
            return {"model_copies": 1, "local_active": self.local_active,
                    "local_waiters": self.local_waiters,
                    "local_phases_finished": self.local_completed,
                    "local_phase_seconds": self.local_seconds}

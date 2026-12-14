"""Offline tests: actual native loops/scorers, fake HTTP, no paid calls."""
import concurrent.futures
import contextlib
import json
import importlib.util
from pathlib import Path
import sqlite3
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="backslashreplace")
from evaluation_tools.checkpoint_runtime import ApiPause, Execution, RunLock, read_progress
from evaluation_tools.parallel_runtime import (
    ACTIVE, ConcurrentExecution, NetworkGate, RunnerStopped,
    backup_checkpoints, dispatch, shared_store,
)
from evaluation_tools.test_checkpoint_runtime import Tests as Fixtures, Generator, Server


class VirtualClock:
    def __init__(self):
        self.value = 1000.0
    def __call__(self):
        return self.value


class UnpacedGate(NetworkGate):
    """Isolate concurrency/checkpoint tests; production pacing tested separately."""
    def delay(self, now):
        return 0


class HttpServer(Server):
    def __init__(self):
        super().__init__()
        self.lock = threading.Lock()
        self.fail_at = None
        self.status = 401
        self.sent = []

    def request(self, prompt, budget):
        import httpx
        response = httpx.post("https://offline.invalid/v1/chat/completions",
            json={"prompt": repr(prompt), "max_tokens": budget, "temperature": 0.0}, timeout=600.0)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    def post(self, *args, **kwargs):
        import httpx
        with self.lock:
            self.sent.append(kwargs)
            number = len(self.sent)
        # Deliberately complete concurrent calls out of dataset order.
        time.sleep(0.01 if number % 2 else 0.002)
        status = self.status if number == self.fail_at else 200
        budget = kwargs["json"]["max_tokens"]
        value = json.dumps({"relevant": False, "reason": "fixture"}) if budget == 200 else "Phản hồi tiếng Việt đã lưu"
        body = {"choices": [{"message": {"content": value}}]} if status == 200 else {"error": "offline fixture"}
        return httpx.Response(status, json=body, request=httpx.Request("POST", args[0]))


class Tests(unittest.TestCase):
    def setUp(self):
        self.fixtures = Fixtures()
        self.fixtures.setUp()
        self.base = self.fixtures.base

    def tearDown(self):
        self.fixtures.tearDown()

    def test_spacing_rolling_cap_failure_count_and_restart(self):
        clock = VirtualClock()
        gate = NetworkGate(self.base / "rate.db", cooldown=0, clock=clock, wall=clock)
        execution = SimpleNamespace(stage="planner", current="sample", ordinal=1, guard_pause=lambda: None)
        stamps = []
        for i in range(150):
            clock.value += gate.delay(clock())
            token = gate.acquire(execution)
            stamps.append(clock())
            gate.release(token, status=500 if i % 7 == 0 else 200)
        self.assertTrue(all(b - a >= 1.875 for a, b in zip(stamps, stamps[1:])))
        for stamp in stamps:
            self.assertLessEqual(sum(stamp - 60 < x <= stamp for x in stamps), 35)
        self.assertEqual(gate.db.execute("SELECT COUNT(*) FROM network_attempts").fetchone()[0], 150)
        gate.close()
        gate = NetworkGate(self.base / "rate.db", clock=clock, wall=clock)
        self.assertGreaterEqual(gate.delay(clock()), 65)
        gate.close()

    def test_no_burst_after_stall_and_hard_rolling_ceiling(self):
        clock = VirtualClock()
        gate = NetworkGate(self.base / "rate.db", cooldown=0, clock=clock, wall=clock)
        gate.sent.extend([clock()] * 35)
        self.assertEqual(gate.delay(clock()), 60)
        clock.value += 100
        e = SimpleNamespace(stage="planner", current="sample", ordinal=1, guard_pause=lambda: None)
        token = gate.acquire(e)
        self.assertAlmostEqual(gate.delay(clock()), 1.875)
        gate.release(token, status=200)
        gate.close()

    def test_invalid_limit_refused_and_stop_never_dispatches(self):
        with self.assertRaises(ValueError):
            NetworkGate(self.base / "rate.db", ceiling=40)
        gate = NetworkGate(self.base / "rate.db", cooldown=0)
        gate.stop("operator")
        e = SimpleNamespace(stage="planner", current="sample", ordinal=1, guard_pause=lambda: None)
        with self.assertRaises(RunnerStopped):
            gate.acquire(e)
        self.assertEqual(gate.db.execute("SELECT COUNT(*) FROM network_attempts").fetchone()[0], 0)
        gate.close()

    def test_fifo_and_in_flight_bound(self):
        gate = UnpacedGate(self.base / "rate.db", cooldown=0, initial=2, maximum=2)
        e = SimpleNamespace(stage="planner", current="sample", ordinal=1, guard_pause=lambda: None)
        held = [gate.acquire(e), gate.acquire(e)]
        order = []
        def queued(index):
            token = gate.acquire(e)
            order.append(index)
            self.assertLessEqual(gate.snapshot()["in_flight"], 2)
            time.sleep(0.005)
            gate.release(token, status=200)
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
            fs = []
            for i in range(5):
                fs.append(pool.submit(queued, i))
                deadline = time.monotonic() + 5
                while gate.snapshot()["waiting"] < i + 1:
                    if time.monotonic() > deadline:
                        self.fail("worker did not queue")
                    time.sleep(0.005)
            gate.release(held[0], status=200)
            for future in fs:
                future.result(timeout=5)
        gate.release(held[1], status=200)
        self.assertEqual(order, list(range(5)))
        gate.close()

    def _parallel(self, stage, server, run, shards=3):
        module, old = self.fixtures.fixture(stage, server, name=run)
        folder, identity = old.run, {"fixture": True}
        old.close()
        store = shared_store(folder, stage, module, identity)
        gate = UnpacedGate(folder / "rate.db", cooldown=0)
        export_lock = threading.RLock()
        modules = []
        for slot in range(shards):
            mod, unused = self.fixtures.fixture(stage, server, name=run)
            unused.close()
            modules.append(mod)
        def work(slot):
            # Distinct module globals and SQLite sample state per worker.
            mod = modules[slot]
            engine = ConcurrentExecution(folder, stage, mod, identity, store=store,
                gate=gate, export_lock=export_lock, stop_on_quota=True)
            engine.predict(Generator, indices=list(range(slot, len(engine.dataset), shards)))
            return engine
        with patch("httpx.post", server.post), dispatch(Generator, gate):
            with concurrent.futures.ThreadPoolExecutor(max_workers=shards) as pool:
                fs = [pool.submit(work, i) for i in range(shards)]
                engines, failures = [], []
                for future in fs:
                    try:
                        engines.append(future.result(timeout=20))
                    except BaseException as exc:
                        failures.append(exc)
        engine = Execution(folder, stage, module, identity, store=store, stop_on_quota=True)
        return engine, gate, store, failures

    def test_native_parallel_planner_order_no_duplicates_and_metric_equality(self):
        server = HttpServer()
        engine, gate, store, failures = self._parallel("planner", server, "planner")
        try:
            self.assertEqual(failures, [])
            rows = engine.ordered_records()
            self.assertEqual([r["id"] for r in rows], [r["id"] for r in engine.dataset])
            self.assertEqual(len(server.sent), 3)
            self.assertEqual(store.db.execute("SELECT COUNT(*) FROM sample_history").fetchone()[0], 3)
            report = engine.score()
            self.assertEqual(report, engine.module.score(rows, engine.dataset, rewrite_sim=True))
            before = json.loads(json.dumps(server.sent))
            # A second execution does not send completed samples again.
            with patch("httpx.post", server.post):
                engine.predict(Generator)
            self.assertEqual(server.sent, before)
            self.assertTrue(all(x["json"]["max_tokens"] == 800 for x in server.sent))
            self.assertIsNone(ACTIVE.get())
        finally:
            gate.close()
            store.close()

    def test_two_stages_share_gate_and_context_without_crosstalk(self):
        server = HttpServer()
        folder = self.base / "combined"
        folder.mkdir()
        modules, stores, engines = {}, {}, {}
        for stage in ("planner", "retrieval"):
            mod, old = self.fixtures.fixture(stage, server, name="combined_" + stage)
            old.close()
            modules[stage] = mod
            stores[stage] = shared_store(folder, stage, mod, {"fixture": True})
        gate = UnpacedGate(folder / "rate.db", cooldown=0)
        def work(stage):
            engine = ConcurrentExecution(folder, stage, modules[stage], {"fixture": True},
                store=stores[stage], gate=gate, export_lock=threading.RLock(), stop_on_quota=True)
            engine.predict(Generator)
            return engine
        try:
            with patch("httpx.post", server.post), dispatch(Generator, gate):
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    fs = {s: pool.submit(work, s) for s in modules}
                    engines = {s: f.result(timeout=20) for s, f in fs.items()}
            self.assertEqual(len(server.sent), 15)  # 3 Planner + 2*(expansion+5 judges)
            by_stage = dict(gate.db.execute("SELECT stage,COUNT(*) FROM network_attempts GROUP BY stage"))
            self.assertEqual(by_stage, {"planner": 3, "retrieval": 12})
            self.assertTrue(all(not j["relevant"] for row in engines["retrieval"].ordered_records() for j in row["judged"]))
            report = engines["retrieval"].score()
            self.assertEqual(report, modules["retrieval"].score(engines["retrieval"].ordered_records()))
        finally:
            gate.close()
            for store in stores.values():
                store.close()

    def test_quota_stops_and_resume_replays_partial_judges_without_extra_calls(self):
        server = HttpServer()
        server.fail_at = 4
        engine, gate, store, failures = self._parallel("retrieval", server, "retrieval", shards=1)
        folder = engine.run
        try:
            self.assertTrue(any(isinstance(x, ApiPause) for x in failures))
            self.assertEqual(len(server.sent), 4)
            self.assertEqual(len(engine.ordered_records()), 0)
            self.assertEqual(store.db.execute("SELECT COUNT(*) FROM calls").fetchone()[0], 3)
            snapshot = backup_checkpoints(folder, "test_backup")
            with contextlib.closing(sqlite3.connect(snapshot / "retrieval.sqlite3")) as db:
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
        finally:
            gate.close()
            store.close()
        # Explicit operator resume, no retry during the failed execution.
        (folder / "quota_pause.json").unlink()
        server.fail_at = None
        engine, gate, store, failures = self._parallel("retrieval", server, "retrieval", shards=1)
        try:
            self.assertEqual(failures, [])
            self.assertEqual(len(engine.ordered_records()), 2)
            self.assertEqual(len(server.sent), 13)  # 12 successes + 1 failed attempt
            self.assertEqual(store.db.execute("SELECT COUNT(*) FROM calls WHERE active=1").fetchone()[0], 12)
        finally:
            gate.close()
            store.close()

    def test_http_500_stops_without_retry_or_completed_fake_prediction(self):
        server = HttpServer()
        server.fail_at, server.status = 1, 500
        engine, gate, store, failures = self._parallel("planner", server, "http500", shards=1)
        try:
            self.assertTrue(gate.halted.is_set())
            self.assertEqual(len(server.sent), 1)
            self.assertEqual(len(engine.ordered_records()), 0)
            self.assertEqual(read_progress(store.path)["failed"], 1)
        finally:
            gate.close()
            store.close()

    def test_429_drains_successful_in_flight_calls_and_blocks_waiters(self):
        server = HttpServer()
        server.fail_at, server.status = 2, 429
        engine, gate, store, failures = self._parallel("planner", server, "rate429", shards=3)
        try:
            self.assertTrue(any(isinstance(x, (ApiPause, RunnerStopped)) for x in failures))
            successes = gate.db.execute("SELECT COUNT(*) FROM network_attempts WHERE http_status=200").fetchone()[0]
            self.assertEqual(store.db.execute("SELECT COUNT(*) FROM calls").fetchone()[0], successes)
            self.assertEqual(len(engine.ordered_records()), successes)
            self.assertLessEqual(len(server.sent), 3)
            self.assertEqual(gate.active, 0)
        finally:
            gate.close()
            store.close()

    def test_structured_http200_quota_error_is_never_cached(self):
        import httpx
        server = HttpServer()
        def post(*args, **kwargs):
            server.sent.append(kwargs)
            return httpx.Response(200, json={"error": {"code": "insufficient_quota"}},
                                  request=httpx.Request("POST", args[0]))
        server.post = post
        engine, gate, store, failures = self._parallel("planner", server, "bodyquota", shards=1)
        try:
            self.assertTrue(any(isinstance(x, ApiPause) for x in failures))
            self.assertEqual(len(server.sent), 1)
            self.assertEqual(store.db.execute("SELECT COUNT(*) FROM calls").fetchone()[0], 0)
            self.assertEqual(len(engine.ordered_records()), 0)
        finally:
            gate.close()
            store.close()

    def test_transport_error_stops_with_no_retry(self):
        import httpx
        server = HttpServer()
        def post(*args, **kwargs):
            server.sent.append(kwargs)
            raise httpx.ReadTimeout("offline simulated timeout")
        server.post = post
        engine, gate, store, failures = self._parallel("planner", server, "timeout", shards=1)
        try:
            self.assertTrue(gate.halted.is_set())
            self.assertEqual(len(server.sent), 1)
            self.assertEqual(len(engine.ordered_records()), 0)
            self.assertEqual(store.db.execute("SELECT COUNT(*) FROM calls").fetchone()[0], 0)
        finally:
            gate.close()
            store.close()

    def test_stage_lock_blocks_duplicate_parallel_or_serial_writer(self):
        path = self.base / "planner.lock"
        with RunLock(path):
            with self.assertRaises(RuntimeError):
                with RunLock(path):
                    self.fail("duplicate writer entered")

    def test_coordinator_completes_two_stages_and_never_schedules_system(self):
        from source.generate import generate
        from source.core import config
        server = HttpServer()
        spec = importlib.util.spec_from_file_location("offline_parallel_coordinator",
            ROOT / "runs/gpt6sol_20261211/run_parallel_evals.py")
        coordinator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(coordinator)
        folder = self.base / "end_to_end"
        folder.mkdir()
        templates = {}
        for stage in ("planner", "retrieval"):
            module, engine = self.fixtures.fixture(stage, server, name="e2e_" + stage)
            engine.close()
            templates[stage] = module
        def load(root, run, stage):
            self.assertIn(stage, ("planner", "retrieval"))
            module, engine = self.fixtures.fixture(stage, server, name="e2e_" + stage)
            engine.close()
            return module
        # Fixture creation writes datasets: prepare separate worker module
        # objects sequentially instead of writing them from concurrent threads.
        prepared = {s: [load(ROOT, folder, s) for _ in range(4)] for s in templates}
        module_lock = threading.Lock()
        def isolated_load(root, run, stage):
            self.assertIn(stage, prepared)
            with module_lock:
                return prepared[stage].pop()
        with patch.object(coordinator, "RUN", folder), patch.object(coordinator, "PLANNER_WORKERS", 2), \
             patch.object(coordinator, "lineage", return_value={"fixture": True}), \
             patch.object(coordinator, "load_module", isolated_load), \
             patch.object(coordinator, "NetworkGate", UnpacedGate), \
             patch.object(coordinator, "ensure_qdrant", lambda: None), \
             patch.object(coordinator, "available_memory", return_value={"physical_gib": 20, "commit_gib": 20}), \
             patch.object(coordinator.environment, "release", lambda: None), \
             patch.object(config, "Settings", lambda: SimpleNamespace(LLM_PROVIDER="openai")), \
             patch.object(generate, "Gemini_Generate", Generator), patch("httpx.post", server.post):
            self.assertEqual(coordinator.main(), 0)
        status = json.loads((folder / "parallel_status.json").read_text(encoding="utf-8"))
        self.assertFalse(status["system_scheduled"])
        self.assertIsNone(status["checkpoints"]["system"])
        self.assertEqual(status["state"], "completed_planner_retrieval_system_deferred")
        self.assertEqual(status["checkpoints"]["planner"]["completed"], 3)
        self.assertEqual(status["checkpoints"]["retrieval"]["completed"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

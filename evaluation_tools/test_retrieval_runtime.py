"""Offline native Retrieval tests: one pipeline, independent sample contexts."""
import concurrent.futures
import contextlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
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

from evaluation_tools.checkpoint_runtime import ApiPause, Execution, Store, atomic_json, file_hash, read_progress
from evaluation_tools.parallel_runtime import ConcurrentExecution, dispatch, shared_store
from evaluation_tools.retrieval_runtime import SharedRetrievalPipeline
from evaluation_tools.test_checkpoint_runtime import Generator, load, message
from evaluation_tools.test_parallel_runtime import HttpServer, UnpacedGate


class QueryGenerator(Generator):
    def generate_query(self, query):
        self._make_model(temperature=0.0).invoke(message(query))
        return [query, query + " biến thể"]


class CpuState:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = self.maximum = self.builds = self.reranks = 0

    @contextlib.contextmanager
    def operation(self):
        with self.lock:
            self.active += 1
            self.maximum = max(self.maximum, self.active)
        try:
            time.sleep(0.01)
            yield
        finally:
            with self.lock:
                self.active -= 1


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="legalqa-retrieval-only-")
        self.folder = Path(self.temp.name)
        self.server, self.cpu = HttpServer(), CpuState()
        self.identity = {"fixture": "shared_native_retrieval"}
        self.network = patch("socket.create_connection", side_effect=AssertionError("Network disabled"))
        self.network.start()
        module = load("retrieval")
        self.data = json.loads(module.DATASET.read_text(encoding="utf-8"))[:4]
        self.dataset = self.folder / "dataset.json"
        atomic_json(self.dataset, self.data)

    def tearDown(self):
        self.network.stop()
        self.temp.cleanup()

    def module(self):
        module = load("retrieval")
        module.DATASET = self.dataset
        module.CACHE, module.REPORT = self.folder / "cache.json", self.folder / "report.json"
        cpu, server = self.cpu, self.server
        class Search:
            def build_metadata_filter(self, entities):
                return {"original_entities": entities}
            def search_documents(self, query, filter=None):
                with cpu.operation():
                    return [(query, filter)]
        class Rerank:
            def reciprocal_rank_fusion(self, results):
                return results
            def rerank_documents_finetune(self, query, documents):
                with cpu.operation():
                    cpu.reranks += 1
                    return [(query + " văn bản " + str(i), {"doc_metadata": {
                        "SoHieu": "Law" + str(i), "Article": "Điều " + str(i)}}) for i in range(5)]
        def build():
            cpu.builds += 1
            return None, QueryGenerator(server), Search(), Rerank()
        module._build_pipeline = build
        return module

    def tokenization(self):
        return patch.dict(sys.modules, {"pyvi": SimpleNamespace(ViTokenizer=SimpleNamespace(tokenize=lambda q: q))})

    def parallel(self, workers=4):
        module = self.module()
        store = shared_store(self.folder, "retrieval", module, self.identity)
        gate = UnpacedGate(self.folder / "rate.db", cooldown=0)
        shared = SharedRetrievalPipeline(module._build_pipeline())
        modules = [self.module() for _ in range(workers)]
        export_lock = threading.RLock()
        def work(slot):
            engine = ConcurrentExecution(self.folder, "retrieval", modules[slot], self.identity,
                store=store, gate=gate, export_lock=export_lock, stop_on_quota=True)
            with shared.bind(modules[slot]):
                engine.predict(Generator, indices=list(range(slot, len(self.data), workers)))
        failures = []
        with self.tokenization(), patch("httpx.post", self.server.post), dispatch(Generator, gate):
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(work, i) for i in range(workers)]
                for future in futures:
                    try:
                        future.result(timeout=20)
                    except BaseException as exc:
                        failures.append(exc)
        engine = Execution(self.folder, "retrieval", module, self.identity, store=store)
        return engine, store, gate, shared, failures

    def test_native_helper_single_build_local_serialization_metric_order_and_exact_budget(self):
        barrier = threading.Barrier(2)
        original = self.server.post
        count_lock, expansions = threading.Lock(), [0]
        def post(*args, **kwargs):
            if kwargs["json"]["max_tokens"] == 4096:
                with count_lock:
                    expansions[0] += 1
                    n = expansions[0]
                if n <= 2:
                    barrier.wait(timeout=10)  # proves expansions are not local-lock serialized
            return original(*args, **kwargs)
        self.server.post = post
        engine, store, gate, shared, failures = self.parallel()
        try:
            self.assertEqual(failures, [])
            self.assertEqual(self.cpu.builds, 1)
            self.assertEqual(self.cpu.maximum, 1)
            self.assertEqual(self.cpu.reranks, 4)
            self.assertEqual(shared.snapshot()["local_active"], 0)
            self.assertEqual(shared.snapshot()["local_waiters"], 0)
            self.assertEqual(len(self.server.sent), 24)
            self.assertEqual([r["id"] for r in engine.ordered_records()], [r["id"] for r in self.data])
            self.assertEqual(engine.score(), engine.module.score(engine.ordered_records()))
            self.assertEqual(store.db.execute("SELECT COUNT(*) FROM calls WHERE active=1").fetchone()[0], 24)
            self.assertEqual(store.db.execute("SELECT COUNT(*) FROM steps WHERE active=1").fetchone()[0], 4)
            self.assertTrue(all(not j["relevant"] for row in engine.ordered_records() for j in row["judged"]))
        finally:
            gate.close()
            store.close()

    def test_existing_serial_partial_checkpoint_reused_after_switch_to_shared_pipeline(self):
        self.server.fail_at = 4
        module = self.module()
        engine = Execution(self.folder, "retrieval", module, self.identity, stop_on_quota=True)
        with self.tokenization(), patch("httpx.post", self.server.post):
            with self.assertRaises(ApiPause):
                engine.predict(Generator)
        self.assertEqual(len(self.server.sent), 4)
        self.assertEqual(engine.store.db.execute("SELECT COUNT(*) FROM calls").fetchone()[0], 3)
        self.assertEqual(self.cpu.reranks, 1)
        engine.close()
        (self.folder / "quota_pause.json").unlink()  # explicit operator resume in fixture
        self.server.fail_at = None
        engine, store, gate, shared, failures = self.parallel()
        try:
            self.assertEqual(failures, [])
            self.assertEqual(len(engine.ordered_records()), 4)
            self.assertEqual(len(self.server.sent), 25)  # 24 successful calls + 1 failed; no duplicate paid success
            self.assertEqual(self.cpu.reranks, 4)  # old top-5 replayed, not recomputed
            self.assertEqual(shared.snapshot()["local_phases_finished"], 3)
        finally:
            gate.close()
            store.close()

    def test_concurrent_quota_pause_drains_successful_calls_and_releases_local_lock(self):
        self.server.fail_at = 6
        engine, store, gate, shared, failures = self.parallel()
        try:
            self.assertTrue(gate.halted.is_set())
            self.assertTrue(any(isinstance(e, ApiPause) for e in failures))
            self.assertEqual(gate.active, 0)
            self.assertEqual(shared.snapshot()["local_active"], 0)
            self.assertEqual(shared.snapshot()["local_waiters"], 0)
            self.assertTrue(shared.local_lock.acquire(blocking=False))
            shared.local_lock.release()
            successful = gate.db.execute("SELECT COUNT(*) FROM network_attempts WHERE http_status=200").fetchone()[0]
            self.assertEqual(store.db.execute("SELECT COUNT(*) FROM calls WHERE active=1").fetchone()[0], successful)
        finally:
            gate.close()
            store.close()

    def test_empty_retrieval_remains_valid_and_releases_shared_pipeline(self):
        original_module = self.module
        def module():
            mod = original_module()
            build = mod._build_pipeline
            def empty():
                parts = build()
                parts[3].reciprocal_rank_fusion = lambda results: []
                return parts
            mod._build_pipeline = empty
            return mod
        self.module = module
        engine, store, gate, shared, failures = self.parallel()
        try:
            self.assertEqual(failures, [])
            self.assertEqual(len(engine.ordered_records()), 4)
            self.assertTrue(all(row["judged"] == [] for row in engine.ordered_records()))
            self.assertEqual(len(self.server.sent), 4)  # expansion only, no fake judges
            self.assertEqual(shared.snapshot()["local_active"], 0)
            self.assertEqual(engine.score()["overall"]["hit@5"], 0)
        finally:
            gate.close()
            store.close()

    def test_coordinator_only_retrieval_one_build_and_resume_without_model_or_http(self):
        from source.generate import generate
        from source.core import config
        spec = importlib.util.spec_from_file_location("offline_retrieval_coordinator",
            ROOT / "runs/gpt6sol_20261211/run_retrieval_evals.py")
        coordinator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(coordinator)
        planner = Store(self.folder / "checkpoints/planner.sqlite3", {"planner_fixture": True})
        planner.sample("immutable_planner_row", {"id": "already_done", "prediction": {"tool": "rag"}}, True)
        planner.close()
        planner_hash = file_hash(self.folder / "checkpoints/planner.sqlite3")
        def isolated(root, run, stage):
            self.assertEqual(stage, "retrieval")
            return self.module()
        with patch.object(coordinator, "RUN", self.folder), patch.object(coordinator, "RETRIEVAL_WORKERS", 4), \
             patch.object(coordinator, "lineage", return_value=self.identity), \
             patch.object(coordinator, "load_module", isolated), \
             patch.object(coordinator, "NetworkGate", UnpacedGate), \
             patch.object(coordinator, "ensure_qdrant", lambda: None), \
             patch.object(coordinator, "available_memory", return_value={"physical_gib": 20, "commit_gib": 20}), \
             patch.object(config, "Settings", lambda: SimpleNamespace(LLM_PROVIDER="openai")), \
             patch.object(generate, "Gemini_Generate", Generator), \
             self.tokenization(), patch("httpx.post", self.server.post):
            self.assertEqual(coordinator.main(), 0)
            builds, requests = self.cpu.builds, len(self.server.sent)
            self.assertEqual(coordinator.main(), 0)
            self.assertEqual(self.cpu.builds, builds)
            self.assertEqual(len(self.server.sent), requests)
        self.assertEqual(self.cpu.builds, 1)
        status = json.loads((self.folder / "retrieval_status.json").read_text(encoding="utf-8"))
        self.assertEqual(status["state"], "completed_retrieval_planner_preserved_system_deferred")
        self.assertEqual(status["checkpoints"]["planner"]["completed"], 1)
        self.assertEqual(file_hash(self.folder / "checkpoints/planner.sqlite3"), planner_hash)
        self.assertIsNone(status["checkpoints"]["system"])
        self.assertFalse(status["planner_scheduled"])
        self.assertFalse(status["system_scheduled"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

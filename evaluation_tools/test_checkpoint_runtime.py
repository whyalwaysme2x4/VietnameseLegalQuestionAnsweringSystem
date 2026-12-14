"""Offline interruption tests using the actual original eval loops and scorers."""
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation_tools.checkpoint_runtime import Execution, RunLock, Store, atomic_bytes, atomic_json, read_progress


def load(stage):
    files = {"planner": "Agentic_RAG/eval/eval_planner.py", "retrieval": "Eval_Retrieval/eval_retrieval_llm_judge.py",
             "system": "Eval_System/eval_system.py"}
    spec = importlib.util.spec_from_file_location("checkpoint_test_" + stage, ROOT / "source_research" / files[stage])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Clock:
    def __init__(self):
        self.value = 0

    def time(self):
        self.value += 1
        return self.value


class Server:
    def __init__(self, interrupt=None, failure=None):
        self.calls = []
        self.interrupt = interrupt
        self.failure = failure
        self.relevant = True

    def request(self, prompt, budget):
        text = repr(prompt)
        self.calls.append((text, budget))
        if len(self.calls) == self.interrupt:
            raise KeyboardInterrupt()
        if len(self.calls) == self.failure:
            exc = RuntimeError("offline simulated quota error")
            exc.response = SimpleNamespace(status_code=429)
            raise exc
        return json.dumps({"relevant": self.relevant, "reason": "fixture"}) if budget == 200 else "Phản hồi tiếng Việt đã lưu"


class Generator:
    def __init__(self, server):
        self.server = server

    def _make_model(self, temperature=0.0, max_tokens=4096, top_p=1.0):
        from langchain_core.runnables import RunnableLambda
        return RunnableLambda(lambda prompt: self.server.request(prompt, max_tokens))


def message(text):
    from langchain_core.messages import HumanMessage
    return [HumanMessage(content=text)]


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="legalqa-checkpoint-tests-")
        self.base = Path(self.temp.name)
        self.network = patch.object(socket, "create_connection", side_effect=AssertionError("Network disabled"))
        self.network.start()

    def tearDown(self):
        self.network.stop()
        self.temp.cleanup()

    def fixture(self, stage, server, name="run", post_response_interrupt=False):
        module = load(stage)
        folder = self.base / name
        folder.mkdir(exist_ok=True)
        if stage == "planner":
            original = json.loads(module.DATASET_PATH.read_text(encoding="utf-8"))[:3]
            for i, row in enumerate(original):
                row["user_query"] = "q" + str(i)
            dataset = folder / "dataset.json"
            atomic_json(dataset, original)
            module.DATASET_PATH, module.CACHE_PATH, module.REPORT_PATH = dataset, folder / "cache.json", folder / "report.json"
            gen = Generator(server)

            class Planner:
                def plan(self, query, context, web):
                    gen._make_model(temperature=0.0, max_tokens=800).invoke(message(query))
                    if post_response_interrupt and query == "q1":
                        raise KeyboardInterrupt()
                    row = next(x for x in original if x["user_query"] == query)
                    return SimpleNamespace(intent=row["expected_intent"], tool=row["expected_tool"],
                        rewritten_query=row["expected_rewritten_query"], entities=row["expected_entities"],
                        needs_clarification=row["expected_needs_clarification"], reason="fixture")

            module._build_planner = lambda: Planner()
            module._make_embedder = lambda: (lambda a, b: 0.75)
        elif stage == "retrieval":
            original = json.loads(module.DATASET.read_text(encoding="utf-8"))[:2]
            dataset = folder / "dataset.json"
            atomic_json(dataset, original)
            module.DATASET, module.CACHE, module.REPORT = dataset, folder / "cache.json", folder / "report.json"
            gen = Generator(server)
            module._build_pipeline = lambda: (None, gen, None, None)

            def retrieve(g, search, rerank, query, entities, use_filter):
                self.assertTrue(use_filter)
                g._make_model(temperature=0.0).invoke(message(query))
                return [{"content": query + " văn bản " + str(i), "sohieu": str(i), "article": "Điều 1"} for i in range(5)]

            module._retrieve_top5 = retrieve
        else:
            import csv, io
            original = [{"domain": "giaoThong_VanTai", "question": "q" + str(i), "answer": "Phản hồi tiếng Việt đã lưu"} for i in range(2)]
            dataset = folder / "dataset.csv"
            stream = io.StringIO(newline="")
            writer = csv.DictWriter(stream, fieldnames=list(original[0]))
            writer.writeheader()
            writer.writerows(original)
            atomic_bytes(dataset, stream.getvalue().encode("utf-8"))
            module.DATASET, module.CACHE, module.REPORT = dataset, folder / "cache.csv", folder / "report.json"
            gen = Generator(server)

            class Orchestrator:
                def run(self, question, session_id, web_search_enabled):
                    assert session_id is None and web_search_enabled is False
                    yield 'data: ' + json.dumps({"type": "plan", "intent": "legal", "tool": "rag"}) + '\n\n'
                    try:
                        for budget in (800, 4096, 500, 8192, 600):
                            answer = gen._make_model(max_tokens=budget).invoke(message(question))
                    except Exception:
                        yield 'data: ' + json.dumps({"type": "error"}) + '\n\n'
                        return
                    yield 'data: ' + json.dumps({"type": "final", "answer": answer, "references": ["ref"]}) + '\n\n'

            module._build_orchestrator = Orchestrator
            module._make_embedder = lambda: SimpleNamespace(embeddings_bkai=SimpleNamespace(
                embed_documents=lambda texts: [[float(len(s)), 1.0] for s in texts]))
        module.time = Clock()
        engine = Execution(folder, stage, module, {"fixture": True})
        return module, engine

    def test_planner_resume_preserves_completed_rows_and_partial_response(self):
        server = Server()
        module, engine = self.fixture("planner", server, post_response_interrupt=True)
        with self.assertRaises(KeyboardInterrupt):
            engine.predict(Generator)
        saved = engine.ordered_records()
        self.assertEqual(len(saved), 1)
        self.assertEqual(len(server.calls), 2)
        engine.close()
        module, engine = self.fixture("planner", server)
        engine.predict(Generator)
        self.assertEqual(len(server.calls), 3)
        self.assertEqual(engine.ordered_records()[0], saved[0])
        actual = engine.score()
        expected = module.score(engine.ordered_records(), engine.dataset, rewrite_sim=True)
        self.assertEqual(actual, expected)
        self.assertEqual(read_progress(engine.store.path)["phase"], "completed")
        engine.close()

    def test_retrieval_resumes_between_individual_judges(self):
        server = Server(interrupt=4)
        module, engine = self.fixture("retrieval", server)
        with self.assertRaises(KeyboardInterrupt):
            engine.predict(Generator)
        self.assertEqual(len(engine.ordered_records()), 0)
        engine.close()
        server.interrupt = None
        module, engine = self.fixture("retrieval", server)
        engine.predict(Generator)
        self.assertEqual(len(server.calls), 13)  # 12 successful logical calls, one interrupted request
        self.assertEqual(engine.replayed, 3)
        self.assertEqual(engine.score(), module.score(engine.ordered_records()))
        engine.close()

    def test_api_failed_retrieval_is_not_completed_but_false_judgments_are(self):
        server = Server(failure=3)
        _, engine = self.fixture("retrieval", server)
        engine.predict(Generator)
        self.assertEqual(len(engine.ordered_records()), 1)
        self.assertEqual(read_progress(engine.store.path)["failed"], 1)
        with self.assertRaises(RuntimeError):
            engine.score()
        engine.close()
        server.failure = None
        module, engine = self.fixture("retrieval", server)
        engine.predict(Generator)
        self.assertEqual(len(engine.ordered_records()), 2)
        self.assertEqual(engine.score(), module.score(engine.ordered_records()))
        engine.close()

    def test_missing_key_factory_failure_does_not_become_completed_empty_retrieval(self):
        _, engine = self.fixture("retrieval", Server())

        def missing_key(self, temperature=0.0, max_tokens=4096, top_p=1.0):
            raise ValueError("Missing configured key")

        with patch.object(Generator, "_make_model", missing_key):
            engine.predict(Generator)
        self.assertEqual(len(engine.ordered_records()), 0)
        self.assertEqual(read_progress(engine.store.path)["failed"], 2)
        engine.close()

    def test_quota_pause_stops_native_loop_once_and_resumes_after_key_replacement(self):
        from evaluation_tools.checkpoint_runtime import ApiPause
        server = Server(failure=2)
        _, engine = self.fixture("planner", server)
        engine.stop_on_quota = True
        with self.assertRaises(ApiPause):
            engine.predict(Generator)
        self.assertEqual(len(server.calls), 2)
        self.assertEqual(len(engine.ordered_records()), 1)
        self.assertEqual(read_progress(engine.store.path)["phase"], "paused_api_quota_or_key")
        with self.assertRaises(ApiPause):
            engine.predict(Generator)
        self.assertEqual(len(server.calls), 2)
        engine.close()
        # Explicit operator action after replacing/refilling the key, no auto retry.
        (self.base / "run" / "quota_pause.json").unlink()
        server.failure = None
        _, engine = self.fixture("planner", server)
        engine.stop_on_quota = True
        engine.predict(Generator)
        self.assertEqual(len(server.calls), 4)
        self.assertEqual(len(engine.ordered_records()), 3)
        engine.close()

    def test_http_200_quota_error_is_paused_before_it_can_be_cached_as_an_answer(self):
        import httpx
        from evaluation_tools.checkpoint_runtime import ApiPause
        _, engine = self.fixture("retrieval", Server())
        engine.stop_on_quota = True
        engine.select(engine.keys[0])
        response = httpx.Response(200, json={"error": {"code": "insufficient_quota", "message": "test"}})
        with patch.object(httpx, "post", return_value=response) as post:
            with self.assertRaises(ApiPause):
                with engine.observe_quota(0):
                    httpx.post("https://offline.invalid/v1/chat/completions")
            self.assertEqual(post.call_count, 1)
        self.assertEqual(read_progress(engine.store.path)["saved_calls"], 0)
        engine.close()

    def test_quota_detection_does_not_inspect_successful_answer_text(self):
        import httpx
        from evaluation_tools.checkpoint_runtime import pause_reason
        response = httpx.Response(200, json={"choices": [{"message": {"content": "quota exceeded is example text"}}]})
        self.assertIsNone(pause_reason(response=response))
        for code in (401, 402, 403, 429):
            self.assertIsNotNone(pause_reason(response=httpx.Response(code, json={"error": "offline"})))

    def test_system_resume_replays_agents_and_scoring_is_idempotent(self):
        server = Server(interrupt=4)
        _, engine = self.fixture("system", server)
        with self.assertRaises(KeyboardInterrupt):
            engine.predict(Generator)
        engine.close()
        server.interrupt = None
        module, engine = self.fixture("system", server)
        engine.predict(Generator)
        self.assertEqual(len(server.calls), 11)
        self.assertEqual(engine.replayed, 3)
        first = engine.score()
        original_score = module.score
        module.score = lambda rows: self.fail("Completed scoring was repeated")
        self.assertEqual(first, engine.score())
        module.score = original_score
        # A damaged output is rebuilt from raw records without any model calls.
        engine.cache_path.write_text("broken", encoding="utf-8")
        self.assertEqual(first, engine.score())
        columns = module.pd.read_csv(engine.cache_path).columns.tolist()
        self.assertFalse(any(c.endswith(("_x", "_y")) for c in columns))
        self.assertEqual(len(server.calls), 11)
        engine.close()

    def test_system_empty_nan_like_answers_are_pending(self):
        server = Server(failure=2)
        _, engine = self.fixture("system", server)
        engine.predict(Generator)
        self.assertEqual(len(engine.ordered_records()), 1)
        self.assertFalse(engine.valid({"system_answer": None}))
        self.assertFalse(engine.valid({"system_answer": ""}))
        engine.close()

    def test_request_mismatch_invalidates_following_partial_calls(self):
        store = Store(self.base / "cache.db", {"model": "A"})
        store.response("q", 0, "old", "old value", 1.0)
        store.response("q", 1, "later", "later value", 1.0)
        self.assertEqual(store.lookup("q", 0, "changed"), (False, None))
        self.assertEqual(store.lookup("q", 1, "later"), (False, None))
        self.assertEqual(store.db.execute("SELECT COUNT(*) FROM calls").fetchone()[0], 2)
        store.close()

    def test_local_checkpoint_restores_integer_citations_and_skips_completed_work(self):
        server = Server()
        _, engine = self.fixture("system", server)
        engine.select(engine.keys[0])
        gen = Generator(server)
        executed = []

        def retrieve(query, entities):
            executed.append("retrieve")
            gen._make_model().invoke(message(query))
            return [("văn bản", {"score": 0.75, "doc_metadata": {"Article": "Điều 1"}})]

        def extract(contexts, question):
            executed.append("extract")
            return {0: "trích dẫn", 1: "Không có câu trả lời"}

        with engine.calls(Generator):
            docs = engine.local("retrieve", retrieve, ("query", "entities"))("q", None)
            spans = engine.local("bert", extract, ("contexts", "question"))(["văn bản"], "q")
            gen._make_model(max_tokens=500).invoke(message("grade"))
        # A fresh Grader request must not deactivate BERT at the same ordinal.
        engine.select(engine.keys[0])
        with engine.calls(Generator):
            resumed_docs = engine.local("retrieve", retrieve, ("query", "entities"))("q", None)
            resumed_spans = engine.local("bert", extract, ("contexts", "question"))(["văn bản"], "q")
            gen._make_model(max_tokens=500).invoke(message("grade"))
        self.assertEqual(executed, ["retrieve", "extract"])
        self.assertEqual(docs, resumed_docs)
        self.assertIsInstance(resumed_docs[0], tuple)
        self.assertEqual(spans, resumed_spans)
        self.assertEqual(list(resumed_spans), [0, 1])
        self.assertEqual(len(server.calls), 2)
        engine.close()

    def test_lineage_mismatch_refuses_reuse(self):
        path = self.base / "cache.db"
        Store(path, {"model": "A", "dataset": "one"}).close()
        with self.assertRaises(ValueError):
            Store(path, {"model": "B", "dataset": "one"})

    def test_atomic_replace_failure_keeps_previous_json(self):
        path = self.base / "state.json"
        atomic_json(path, {"completed": 1})
        with patch("evaluation_tools.checkpoint_runtime.os.replace", side_effect=OSError("simulated interruption")):
            with self.assertRaises(OSError):
                atomic_json(path, {"completed": 2})
        self.assertEqual(json.loads(path.read_text()), {"completed": 1})

    def test_lock_prevents_duplicate_writer(self):
        lock = self.base / "stage.lock"
        with RunLock(lock):
            with self.assertRaises(RuntimeError):
                with RunLock(lock):
                    self.fail("Duplicate writer acquired lock")

    def test_forced_process_kill_keeps_commits_rolls_back_partial_and_releases_lock(self):
        db = self.base / "kill.sqlite3"
        ready = self.base / "ready"
        lock = self.base / "kill.lock"
        code = '''
import sys,time
from pathlib import Path
from evaluation_tools.checkpoint_runtime import Store,RunLock
with RunLock(sys.argv[3]):
 s=Store(sys.argv[1], {'fixture':True})
 s.sample('complete', {'value':'đã lưu'}, True)
 s.response('partial',0,'signature','response saved',1.0)
 s.db.execute('BEGIN IMMEDIATE')
 s.db.execute("INSERT INTO samples VALUES ('uncommitted',1,'{}')")
 Path(sys.argv[2]).write_text('ready')
 time.sleep(60)
'''
        process = subprocess.Popen([sys.executable, "-c", code, str(db), str(ready), str(lock)], cwd=ROOT)
        try:
            deadline = time.monotonic() + 15
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(ready.exists())
        finally:
            # Windows venv starts a real interpreter child: killing only the
            # launcher does not simulate shutdown and must not release its lock.
            children = psutil.Process(process.pid).children(recursive=True)
            for child in children:
                child.kill()
            process.kill()
            process.wait(timeout=10)
            psutil.wait_procs(children, timeout=10)
        with RunLock(lock):
            store = Store(db, {"fixture": True})
            self.assertEqual(set(store.records()), {"complete"})
            self.assertEqual(store.lookup("partial", 0, "signature"), (True, "response saved"))
            self.assertEqual(store.db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            store.close()

    def test_audited_legacy_import_preserves_valid_rows_rejects_ambiguous_cache(self):
        module, engine = self.fixture("retrieval", Server())
        row = {k: engine.dataset[0][k] for k in ("id", "domain", "query", "has_entities", "gold_sohieu", "gold_article")}
        row["judged"] = [{"sohieu": "one", "article": "Điều 1", "relevant": False}]
        self.assertEqual(engine.import_legacy_retrieval([row]), 1)
        self.assertEqual(engine.ordered_records(), [row])
        with self.assertRaises(ValueError):
            engine.import_legacy_retrieval([{**row, "judged": []}])
        with self.assertRaises(ValueError):
            engine.import_legacy_retrieval([row], error_ids={row["id"]})
        engine.close()

    def test_false_relevance_is_completed_not_retried_for_a_better_score(self):
        server = Server()
        server.relevant = False
        _, engine = self.fixture("retrieval", server)
        engine.predict(Generator)
        self.assertEqual(len(engine.ordered_records()), 2)
        self.assertTrue(all(not j["relevant"] for r in engine.ordered_records() for j in r["judged"]))
        n = len(server.calls)
        engine.predict(Generator)
        self.assertEqual(len(server.calls), n)
        engine.close()

    def test_interrupted_scoring_resumes_from_raw_without_duplicate_metric_columns(self):
        server = Server()
        module, engine = self.fixture("system", server)
        engine.predict(Generator)
        original = module.score

        def interrupted(frame):
            original(frame)
            raise KeyboardInterrupt()

        module.score = interrupted
        with self.assertRaises(KeyboardInterrupt):
            engine.score()
        self.assertFalse(engine.report_path.exists())
        engine.close()
        module, engine = self.fixture("system", server)
        n = len(server.calls)
        engine.predict(Generator)
        report = engine.score()
        self.assertEqual(report["n_total"], 2)
        self.assertEqual(n, len(server.calls))
        self.assertFalse(any(c.endswith(("_x", "_y")) for c in module.pd.read_csv(engine.cache_path).columns))
        engine.close()

    def test_public_lineage_excludes_credentials_and_detects_model_data_changes(self):
        from evaluation_tools.checkpoint_runtime import lineage
        root = self.base / "project"
        (root / "source").mkdir(parents=True)
        (root / "source" / "prompt.yaml").write_text("prompt: giữ nguyên", encoding="utf-8")
        (root / "dataset").mkdir()
        (root / "dataset" / "corpus.json").write_text("[]")
        (root / "requirements.txt").write_text("original versions")
        for f in ("Agentic_RAG/eval/eval_planner.py", "Agentic_RAG/eval/planner_eval_dataset.json",
                  "Eval_Retrieval/eval_retrieval_llm_judge.py", "Eval_Retrieval/retrieval_eval_dataset.json",
                  "Eval_System/eval_system.py", "Eval_System/eval_system_dataset.csv"):
            p = root / "source_research" / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("fixture")
        cache = self.base / "models"
        cache.mkdir()
        (cache / "model.safetensors").write_bytes(b"unchanged weights")

        class Settings:
            OPENAI_API_KEY = "very-secret-api-value"

            def __getattr__(self, name):
                return "public-configuration"

        settings = Settings()
        with patch.dict(os.environ, {"HF_HUB_CACHE": str(cache), "HF_MODULES_CACHE": str(cache)}):
            a = lineage(root, self.base, settings)
            self.assertNotIn(settings.OPENAI_API_KEY, json.dumps(a))
            settings.OPENAI_API_KEY = "different-secret"
            self.assertEqual(a, lineage(root, self.base, settings))
            (cache / "model.safetensors").write_bytes(b"different weights")
            self.assertNotEqual(a, lineage(root, self.base, settings))


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    unittest.main(verbosity=2)

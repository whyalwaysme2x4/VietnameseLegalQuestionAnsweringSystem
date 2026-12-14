"""Offline native System graph, partition, quota and merge tests. No paid API."""
import concurrent.futures
import contextlib
import copy
import csv
import importlib.util
import io
import json
from pathlib import Path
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

from evaluation_tools.checkpoint_runtime import ApiPause, atomic_bytes, file_hash, unpack
from evaluation_tools.parallel_runtime import dispatch, load_module, backup_checkpoints
from evaluation_tools.system_runtime import (
    SystemExecution, SystemStore, SharedSystemPipeline, partition, merge_bundles,
)
from evaluation_tools.test_parallel_runtime import UnpacedGate


class FakeHttp:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests, self.counts = [], {}
        self.fail_at = None
        self.iterate = self.regenerate = self.no_docs = self.reject = False
        self.cpu_active = self.cpu_maximum = self.builds = self.reranks = self.extracts = 0
        self.embedding_calls = 0

    @contextlib.contextmanager
    def local_operation(self):
        with self.lock:
            self.cpu_active += 1
            self.cpu_maximum = max(self.cpu_maximum, self.cpu_active)
        try:
            time.sleep(0.001)
            yield
        finally:
            with self.lock:
                self.cpu_active -= 1

    def post(self, url, **kwargs):
        import httpx
        with self.lock:
            self.requests.append(kwargs["json"])
            number = len(self.requests)
            budget = kwargs["json"]["max_tokens"]
            if number == self.fail_at:
                return httpx.Response(401, json={"error": "invalid_api_key"}, request=httpx.Request("POST", url))
            self.counts[budget] = self.counts.get(budget, 0) + 1
            count = self.counts[budget]
        if budget == 800:
            output = {"intent": "out_of_scope" if self.reject else "legal", "tool": "web" if self.reject else "rag",
                      "rewritten_query": "Câu hỏi fixture", "entities": None,
                      "needs_clarification": False, "reason": "fixture"}
        elif budget == 4096:
            output = "Biến thể thứ nhất\nBiến thể thứ hai\nBiến thể thứ ba"
        elif budget == 500:
            low = self.iterate and count == 1
            output = {"relevance_score": 0.2 if low else 0.9, "decision": "partial" if low else "sufficient",
                      "missing_aspects": ["fixture"] if low else [],
                      "suggested_query": "Câu hỏi bổ sung" if low else None, "reason": "fixture"}
        elif budget == 8192:
            output = {"answer": "Đáp án sửa fixture" if self.regenerate and count > 1 else "Đáp án fixture", "key": [1]}
        elif budget == 600:
            output = {"is_grounded": not self.regenerate, "confidence": 0.9,
                      "unsupported_claims": ["claim1", "claim2"] if self.regenerate else [], "reason": "fixture"}
        else:
            raise AssertionError("Unexpected native model budget")
        content = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]},
                              request=httpx.Request("POST", url))


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="legalqa-system-tests-")
        self.folder = Path(self.temp.name)
        self.server = FakeHttp()
        self.identity = {"fixture": True, "settings": {"OPENAI_BASE_URL": "https://offline.invalid/v1", "OPENAI_MODEL": "fixture"}}
        self.network = patch("socket.create_connection", side_effect=AssertionError("Real network disabled"))
        self.network.start()
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=["domain", "question", "answer"])
        writer.writeheader()
        self.rows = [{"domain": "fixture", "question": "Câu hỏi " + str(i), "answer": "Đáp án fixture"} for i in range(722)]
        writer.writerows(self.rows)
        self.dataset = self.folder / "dataset.csv"
        atomic_bytes(self.dataset, stream.getvalue().encode("utf-8"))

    def tearDown(self):
        self.network.stop()
        self.temp.cleanup()

    def module(self, part=1):
        module = load_module(ROOT, self.folder, "system")
        module.DATASET = self.dataset
        out = self.folder / ("part" + str(part))
        out.mkdir(exist_ok=True)
        module.CACHE, module.REPORT = out / "predictions.csv", out / "report.json"
        module._build_orchestrator = self.build
        module._make_embedder = self.embedder
        return module

    def embedder(self):
        server = self.server
        class Embeddings:
            def embed_documents(self, texts):
                server.embedding_calls += 1
                return [[float(len(text)), 1.0] for text in texts]
        return SimpleNamespace(embeddings_bkai=Embeddings())

    def build(self):
        from langchain_core.documents import Document
        from source.agent.planner import PlannerAgent
        from source.agent.grader import GraderAgent
        from source.agent.hallucination_checker import HallucinationChecker
        from source.agent.orchestrator import Orchestrator
        from source.generate.generate import Gemini_Generate
        from source.search.utils_search import Qdrant_Utils
        from source.rerank.utils_rerank import Rerank_Utils
        server = self.server
        server.builds += 1
        settings = SimpleNamespace(LLM_PROVIDER="openai", OPENAI_API_KEY="offline-fixture-key",
            OPENAI_BASE_URL="https://offline.invalid/v1", OPENAI_MODEL="fixture",
            YAML_PATH=str(ROOT / "source/core/gemini_prompting.yaml"), GRADER_THRESHOLD=0.6)
        generator = Gemini_Generate(SimpleNamespace(), settings)
        class Search(Qdrant_Utils):
            def search_documents(self, query, top_k=25, filter=None):
                assert top_k == 25
                with server.local_operation():
                    return [] if server.no_docs else [(Document(page_content=f"Văn_bản_{i} nội_dung fixture", metadata={
                        "SoHieu": str(i), "Article": f"Điều {i}", "LoaiVanBan": "Luật"}), 1.0) for i in range(5)]
        class Model:
            def predict(self, pairs):
                with server.local_operation():
                    server.reranks += 1
                    return list(range(len(pairs)))
        rerank = object.__new__(Rerank_Utils)
        rerank.model_finetune = Model()
        class Extract:
            def predict(self, contexts, question):
                with server.local_operation():
                    server.extracts += 1
                    return {i: "Trích xuất " + text for i, text in enumerate(contexts)}
        return Orchestrator(planner=PlannerAgent(generator), grader=GraderAgent(generator, 0.6),
            checker=HallucinationChecker(generator), generator=generator, qdrant_utils=Search(None),
            rerank_utils=rerank, extract_utils=Extract(), search_tools=SimpleNamespace(),
            memory=SimpleNamespace(build_context=lambda *args: self.fail("Memory must not run for session=None")),
            settings=settings, embedding=self.embedder(), max_iterations=2)

    def execute(self, indices, part=1, workers=1):
        from source.generate.generate import Gemini_Generate
        module = self.module(part)
        scope = partition(self.dataset, part)
        identity = {"pipeline": self.identity, "stage": "system", "dataset": file_hash(self.dataset)}
        store = SystemStore(self.folder / "checkpoints" / f"system_part{part}.sqlite3", identity, scope)
        gate = UnpacedGate(self.folder / "api.sqlite3", initial=2, maximum=2, cooldown=0)
        pipeline = SharedSystemPipeline(self.build())
        export_lock = threading.RLock()
        def work(slot):
            worker_module = self.module(part)
            worker_module._build_orchestrator = pipeline.clone
            engine = SystemExecution(self.folder, "system", worker_module, self.identity,
                store=store, scope=scope, gate=gate, export_lock=export_lock, stop_on_quota=True)
            engine.predict(Gemini_Generate, indices=indices[slot::workers])
        failures = []
        with patch("httpx.post", self.server.post), dispatch(Gemini_Generate, gate):
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                for future in [pool.submit(work, n) for n in range(workers)]:
                    try:
                        future.result(timeout=30)
                    except BaseException as exc:
                        failures.append(exc)
        engine = SystemExecution(self.folder, "system", module, self.identity, store=store,
            scope=scope, gate=gate, export_lock=export_lock, stop_on_quota=True)
        return engine, store, gate, failures

    def test_partitions_cover_exact_722_no_overlap_and_stable_original_indices(self):
        a, b, c = [partition(self.dataset, p) for p in (1, 2, 3)]
        self.assertEqual((a["count"], b["count"], c["count"]), (222, 250, 250))
        self.assertFalse(set(a["keys"]) & set(b["keys"]))
        self.assertFalse(set(b["keys"]) & set(c["keys"]))
        self.assertFalse(set(a["keys"]) & set(c["keys"]))
        self.assertEqual(len(a["keys"] + b["keys"] + c["keys"]), 722)
        self.assertTrue(a["keys"][-1].startswith("000221:"))
        self.assertTrue(b["keys"][0].startswith("000222:"))
        self.assertTrue(b["keys"][-1].startswith("000471:"))
        self.assertTrue(c["keys"][0].startswith("000472:"))
        self.assertTrue(c["keys"][-1].startswith("000721:"))

    def test_native_graph_concurrent_samples_citations_integer_spans_and_no_cross_talk(self):
        engine, store, gate, failures = self.execute([0, 221], workers=2)
        try:
            self.assertEqual(failures, [])
            self.assertEqual(self.server.builds, 1)
            self.assertEqual(self.server.cpu_maximum, 1)
            rows = engine.ordered_records()
            self.assertEqual([r["question"] for r in rows], [self.rows[i]["question"] for i in (0, 221)])
            self.assertTrue(all(r["n_references"] == 1 and r["plan_tool"] == "rag" for r in rows))
            self.assertEqual(len(self.server.requests), 10)
            spans = [unpack(json.loads(v)) for (v,) in store.db.execute("SELECT value FROM steps WHERE name='bert_extract'")]
            self.assertTrue(all(list(s) == list(range(5)) and all(type(k) is int for k in s) for s in spans))
            final = [json.loads(v) for (v,) in store.db.execute("SELECT payload FROM events") if json.loads(v).get("type") == "final"]
            self.assertEqual(len(final), 2)
            self.assertTrue(all("Điều 3" in e["references"][0] for e in final))
            checker = [r for r in self.server.requests if r["max_tokens"] == 600]
            self.assertTrue(all("Văn bản 3" in r["messages"][-1]["content"] and "Văn bản 4" not in r["messages"][-1]["content"] for r in checker))
        finally:
            gate.close(); store.close()

    def test_quota_at_every_native_api_step_resumes_without_repeating_paid_successes(self):
        # Full real native branch: Planner, expansion/Grader twice, Generate,
        # Checker, regeneration. Each possible quota boundary is exercised.
        for fail in range(1, 9):
            with self.subTest(api_step=fail):
                original_folder = self.folder
                self.folder = original_folder / str(fail)
                self.folder.mkdir()
                self.server = FakeHttp()
                self.server.iterate = self.server.regenerate = True
                self.server.fail_at = fail
                engine, store, gate, errors = self.execute([0])
                self.assertTrue(any(isinstance(e, ApiPause) for e in errors))
                self.assertEqual(len(engine.ordered_records()), 0)
                self.assertEqual(store.db.execute("SELECT COUNT(*) FROM calls").fetchone()[0], fail-1)
                gate.close(); store.close()
                (self.folder / "quota_pause.json").unlink()  # explicit operator/key-replacement action in fixture
                self.server.fail_at = None
                engine, store, gate, errors = self.execute([0])
                try:
                    self.assertEqual(errors, [])
                    self.assertEqual(len(self.server.requests), 9)  # 8 successes + exactly one quota rejection
                    self.assertEqual(engine.ordered_records()[0]["system_answer"], "Đáp án sửa fixture")
                    self.assertEqual(store.db.execute("SELECT COUNT(*) FROM calls WHERE active=1").fetchone()[0], 8)
                    self.assertEqual(self.server.reranks, 2)
                    self.assertEqual(self.server.extracts, 2)
                    self.assertEqual(gate.active, 0)
                    backup = backup_checkpoints(self.folder, "quota_test_backup")
                    self.assertTrue((backup / "system_part1.sqlite3").exists())
                finally:
                    gate.close(); store.close()
                    self.folder = original_folder

    def test_no_source_and_web_disabled_routing_keep_original_outcomes(self):
        self.server.no_docs = True
        engine, store, gate, errors = self.execute([0])
        try:
            self.assertEqual(errors, [])
            self.assertEqual(engine.ordered_records()[0]["n_references"], 0)
            self.assertEqual([r["max_tokens"] for r in self.server.requests], [800, 4096, 4096, 8192])
        finally:
            gate.close(); store.close()

    def test_web_disabled_enforces_reject_without_retrieval_or_memory(self):
        self.server.reject = True
        engine, store, gate, errors = self.execute([0])
        try:
            self.assertEqual(errors, [])
            self.assertEqual(engine.ordered_records()[0]["plan_tool"], "reject")
            self.assertEqual([r["max_tokens"] for r in self.server.requests], [800, 4096])
            self.assertEqual(self.server.reranks, 0)
        finally:
            gate.close(); store.close()

    def test_concurrent_quota_saves_other_in_flight_successes_and_never_completes_error(self):
        self.server.fail_at = 4
        engine, store, gate, errors = self.execute([0, 1], workers=2)
        try:
            self.assertTrue(gate.halted.is_set())
            self.assertTrue(any(isinstance(e, ApiPause) for e in errors))
            self.assertEqual(gate.active, 0)
            self.assertEqual(store.db.execute("SELECT COUNT(*) FROM calls").fetchone()[0], len(self.server.requests)-1)
            self.assertLess(len(engine.ordered_records()), 2)
        finally:
            gate.close(); store.close()

    def test_out_of_part_indices_and_wrong_part_checkpoint_refused_before_api(self):
        from source.generate.generate import Gemini_Generate
        module, scope = self.module(1), partition(self.dataset, 1)
        identity = {"pipeline": self.identity, "stage": "system", "dataset": file_hash(self.dataset)}
        path = self.folder / "checkpoints/system_part1.sqlite3"
        store = SystemStore(path, identity, scope)
        gate = UnpacedGate(self.folder / "rate.db", cooldown=0)
        engine = SystemExecution(self.folder, "system", module, self.identity, store=store,
            scope=scope, gate=gate, export_lock=threading.RLock())
        try:
            for bad in ([222], [0, 0], [-1], [721]):
                with self.assertRaises(ValueError):
                    engine.predict(Gemini_Generate, indices=bad)
            self.assertEqual(len(self.server.requests), 0)
            store.event(scope["keys"][0], "fixture", 0, {"type":"error","message":"private-provider-key"})
            self.assertNotIn("private-provider-key", store.db.execute("SELECT payload FROM events").fetchone()[0])
        finally:
            gate.close(); store.close()
        with self.assertRaises(ValueError):
            SystemStore(path, identity, partition(self.dataset, 2))

    def test_scoring_interruption_uses_raw_predictions_and_original_metrics_without_api(self):
        module, scope = self.module(1), partition(self.dataset, 1)
        identity = {"pipeline": self.identity, "stage": "system", "dataset": file_hash(self.dataset)}
        store = SystemStore(self.folder / "checkpoints/system_part1.sqlite3", identity, scope)
        gate = UnpacedGate(self.folder / "rate.db", cooldown=0)
        engine = SystemExecution(self.folder, "system", module, self.identity, store=store,
            scope=scope, gate=gate, export_lock=threading.RLock())
        for i,key in enumerate(scope["keys"]):
            store.sample(key,{**self.rows[i],"system_answer":"Đáp án fixture","plan_tool":"rag",
                              "plan_intent":"legal","n_references":1,"latency_ms":10},True)
        original = module.score
        def interrupted(frame):
            original(frame)
            raise KeyboardInterrupt()
        module.score = interrupted
        try:
            with self.assertRaises(KeyboardInterrupt):
                engine.score_part()
            self.assertFalse(engine.report_path.exists())
            module.score = original
            report = engine.score_part()
            expected = original(module.pd.DataFrame(engine.ordered_records()))
            self.assertEqual(report, expected)
            self.assertFalse(any(c.endswith(("_x","_y")) for c in module.pd.read_csv(engine.cache_path).columns))
            self.assertEqual(len(self.server.requests),0)
        finally:
            gate.close(); store.close()

    def test_completed_part_scoring_idempotent_bundle_and_merge_validation(self):
        bundles = []
        for part in (1, 2, 3):
            module, scope = self.module(part), partition(self.dataset, part)
            identity = {"pipeline": self.identity, "stage": "system", "dataset": file_hash(self.dataset)}
            store = SystemStore(self.folder / "checkpoints" / f"system_part{part}.sqlite3", identity, scope)
            gate = UnpacedGate(self.folder / f"rate{part}.db", cooldown=0)
            engine = SystemExecution(self.folder, "system", module, self.identity, store=store,
                scope=scope, gate=gate, export_lock=threading.RLock())
            for i, key in enumerate(scope["keys"], scope["first"]-1):
                store.sample(key, {**self.rows[i], "system_answer": "Đáp án fixture", "plan_intent": "legal",
                                  "plan_tool": "rag", "n_references": 1, "latency_ms": 10}, True)
            try:
                report = engine.score_part()
                self.assertEqual(report["n_total"], scope["count"])
                calls = self.server.embedding_calls
                engine.export()
                self.assertEqual(engine.score_part(), report)
                self.assertEqual(self.server.embedding_calls, calls)
                bundles.append(engine.bundle())
            finally:
                gate.close(); store.close()
        rows, provenance = merge_bundles(self.dataset, bundles)
        self.assertEqual(len(rows), 722)
        self.assertEqual([r["question"] for r in rows], [r["question"] for r in self.rows])
        broken = copy.deepcopy(bundles)
        broken[1]["samples"][0]["key"] = broken[0]["samples"][0]["key"]
        with self.assertRaises(ValueError):
            merge_bundles(self.dataset, broken)
        mixed = copy.deepcopy(bundles)
        mixed[1]["pipeline_identity"]["settings"]["OPENAI_BASE_URL"] = "https://other.invalid/v1"
        with self.assertRaises(ValueError):
            merge_bundles(self.dataset, mixed)
        _, provenance = merge_bundles(self.dataset, mixed, allow_provider_difference=True)
        self.assertTrue(provenance["provider_difference"])
        mixed[1]["pipeline_identity"]["settings"]["OPENAI_MODEL"] = "other-model"
        with self.assertRaises(ValueError):
            merge_bundles(self.dataset, mixed, allow_provider_difference=True)

    def test_coordinator_runs_only_part1_then_resumes_without_more_api(self):
        from source.core import config
        spec = importlib.util.spec_from_file_location("offline_system_coordinator", ROOT / "runs/gpt6sol_20261211/run_system_evals.py")
        coordinator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(coordinator)
        # Only two pending records at opposite ends of part1. The selected
        # scope remains the full original 222, and part2 is never loaded.
        module, scope = self.module(1), partition(self.dataset, 1)
        identity = {"pipeline": self.identity, "stage": "system", "dataset": file_hash(self.dataset)}
        store = SystemStore(self.folder / "checkpoints/system_part1.sqlite3", identity, scope)
        for i, key in enumerate(scope["keys"]):
            if i not in (0, 221):
                store.sample(key, {**self.rows[i], "system_answer": "Đáp án fixture", "plan_intent": "legal",
                                  "plan_tool": "rag", "n_references": 1, "latency_ms": 10}, True)
        store.close()
        def selected(part):
            self.assertEqual(part, 1)
            return self.module(part)
        with patch.object(coordinator, "RUN", self.folder), patch.object(coordinator, "module_for", selected), \
             patch.object(coordinator, "lineage", return_value=self.identity), \
             patch.object(coordinator, "NetworkGate", UnpacedGate), \
             patch.object(coordinator, "ensure_qdrant", lambda: None), \
             patch.object(coordinator, "available_memory", return_value={"physical_gib": 20, "commit_gib": 20}), \
             patch.object(config, "Settings", lambda: SimpleNamespace(LLM_PROVIDER="openai")), \
             patch("httpx.post", self.server.post):
            self.assertEqual(coordinator.run_part(1), 0)
            paid = len(self.server.requests)
            self.assertEqual(coordinator.run_part(1), 0)
            self.assertEqual(len(self.server.requests), paid)
        status = json.loads((self.folder / "system_status.json").read_text(encoding="utf-8"))
        self.assertEqual(status["selected_completed"], 222)
        self.assertEqual(status["selected_total"], 222)
        self.assertFalse(status["other_part_scheduled"])
        self.assertFalse((self.folder / "checkpoints/system_part2.sqlite3").exists())
        self.assertFalse((self.folder / "checkpoints/system_part3.sqlite3").exists())

    def test_each_250_part_runs_only_its_original_boundary_samples(self):
        for part,indices in ((2,[222,471]),(3,[472,721])):
            with self.subTest(part=part):
                self.server=FakeHttp()
                engine,store,gate,errors=self.execute(indices,part=part,workers=2)
                try:
                    self.assertEqual(errors,[])
                    self.assertEqual(engine.scope['count'],250)
                    self.assertEqual([r['question'] for r in engine.ordered_records()],
                                     [self.rows[i]['question'] for i in indices])
                    self.assertEqual(len(self.server.requests),10)
                finally:
                    gate.close(); store.close()

    def test_isolated_teammate_output_keeps_index_but_not_stop_or_checkpoint_state(self):
        spec=importlib.util.spec_from_file_location('teammate_output_test',ROOT/'runs/gpt6sol_20261211/run_system_evals.py')
        coordinator=importlib.util.module_from_spec(spec); spec.loader.exec_module(coordinator)
        base=self.folder/'source_run'; base.mkdir()
        (base/'git_index_manifest.json').write_text('{"original":true}')
        (base/'parallel_stop.json').write_text('{"stop":true}')
        (base/'quota_pause.json').write_text('{"pause":true}')
        target=self.folder/'teammate_run'
        with patch.object(coordinator,'BASE_RUN',base):
            coordinator.configure_run_dir(target)
            self.assertEqual(coordinator.CONTROL_RUN,base)
        self.assertEqual(file_hash(target/'git_index_manifest.json'),file_hash(base/'git_index_manifest.json'))
        self.assertFalse((target/'parallel_stop.json').exists())
        self.assertFalse((target/'quota_pause.json').exists())
        self.assertFalse((target/'checkpoints').exists())

    def test_public_teammate_env_uses_legacy_names_without_exporting_credentials(self):
        from evaluation_tools.prepare_teammate_runtime import environment_example
        from source.core.config import Settings
        from dotenv import dotenv_values
        public={'LLM_PROVIDER':'openai','OPENAI_BASE_URL':'https://offline.invalid/v1','OPENAI_MODEL':'fixture',
                'URL_QDRANT_LOCAL':'http://localhost:6333/','EXIST_COLLECTION_NAME':'Domain_Law',
                'MODEL_EMBEDDING':'embedding','MODEL_EXTRACT':'bert','TOKENIZER':'bert-tokenizer',
                'RERANK':'reranker','YAML_PATH':'gemini_prompting.yaml','PATH_INFOR':'information.json',
                'MAX_ITERATIONS':2,'GRADER_THRESHOLD':0.6,'HALLUCINATION_CHECK_ENABLED':True,
                'DEVICE':{'device':'cuda'},'OPENAI_API_KEY':'never-export-this-secret','TAVILY_API_KEY':'never-export-that-secret'}
        text=environment_example(public)
        self.assertNotIn('never-export',text)
        variables=dotenv_values(stream=io.StringIO(text))
        with patch.dict('os.environ',variables,clear=True):
            settings=Settings()
            self.assertEqual(settings.MODEL_EXTRACT,'bert')
            self.assertEqual(settings.TOKENIZER,'bert-tokenizer')
            self.assertEqual(settings.RERANK,'reranker')
            self.assertEqual(settings.DEVICE,{'device':'cuda'})
            self.assertEqual(settings.YAML_PATH,'gemini_prompting.yaml')
            self.assertEqual(settings.OPENAI_API_KEY,'')

    def test_transfer_rejects_path_traversal_and_never_overwrites_mismatched_cache(self):
        from evaluation_tools.prepare_teammate_runtime import safe_member,copy_verified
        with self.assertRaises(ValueError): safe_member(self.folder,'../outside')
        source,target=self.folder/'source.bin',self.folder/'target.bin'
        source.write_bytes(b'original model'); target.write_bytes(b'other existing model')
        with self.assertRaises(ValueError): copy_verified(source,target,file_hash(source))
        self.assertEqual(target.read_bytes(),b'other existing model')

    def test_handoff_zip_never_copies_keys_stop_markers_checkpoints_or_private_env_examples(self):
        import zipfile
        from evaluation_tools import prepare_teammate_runtime as transfer
        project=self.folder/'zip_project'; project.mkdir()
        base=project/'runs/gpt6sol_20261211'; assets=base/'teammate_runtime'; assets.mkdir(parents=True)
        (project/'main.py').write_text('print("source")')
        for name in ('.env','.env.example','debug.log'):
            (project/name).write_text('private-key-must-not-ship')
        (base/'parallel_stop.json').write_text('{}')
        (base/'system_status.json').write_text('{}')
        (base/'checkpoints').mkdir(); (base/'checkpoints/private.sqlite3').write_text('private')
        for name in ('run_system_evals.py','run_original_evals.py','run_parallel_evals.py','git_index_manifest.json','system_partition_plan.json'):
            (base/name).write_text('fixture')
        (project/'evaluation_tools').mkdir(); (project/'evaluation_tools/tool.py').write_text('# fixture')
        (project/'codex_handoff').mkdir()
        for name in ('SYSTEM_RUNNER.md','TEAMMATE_250.md','TEAMMATE_CODEX_PROMPT.md'): (project/'codex_handoff'/name).write_text('fixture')
        public={'LLM_PROVIDER':'openai','OPENAI_BASE_URL':'https://offline.invalid/v1','OPENAI_MODEL':'fixture',
                'URL_QDRANT_LOCAL':'http://localhost:6333/','EXIST_COLLECTION_NAME':'Domain_Law',
                'MODEL_EMBEDDING':'embedding','MODEL_EXTRACT':'bert','TOKENIZER':'bert','RERANK':'rerank',
                'YAML_PATH':'gemini_prompting.yaml','PATH_INFOR':'information.json','MAX_ITERATIONS':2,
                'GRADER_THRESHOLD':0.6,'HALLUCINATION_CHECK_ENABLED':True,'DEVICE':{'device':'cuda'}}
        (assets/'Domain_Law.snapshot').write_bytes(b'snapshot')
        (assets/'requirements.lock.txt').write_text('fixture==1')
        (assets/'public_runtime.env.example').write_text('private-key-must-not-ship')
        (assets/'.env').write_text('private-key-must-not-ship')
        (assets/'runtime_manifest.json').write_text(json.dumps({'files':{'Domain_Law.snapshot':file_hash(assets/'Domain_Law.snapshot')},'pipeline_identity':{'settings':public}}))
        archive=self.folder/'handoff.zip'
        with patch.object(transfer,'ROOT',project),patch.object(transfer,'BASE',base),patch.object(transfer,'ASSETS',assets), \
             patch.object(transfer.subprocess,'check_output',return_value=b'main.py\0.env\0.env.example\0debug.log\0'):
            transfer.create_zip(archive)
        with zipfile.ZipFile(archive) as zipped:
            names=zipped.namelist()
            self.assertNotIn('.env',names)
            self.assertFalse(any('checkpoints/' in n or n.endswith('parallel_stop.json') or n.endswith('.log') for n in names))
            self.assertTrue(all(b'private-key-must-not-ship' not in zipped.read(n) for n in names))
            self.assertIn(b'OPENAI_API_KEY=\n',zipped.read('.env.example'))


if __name__ == "__main__":
    unittest.main(verbosity=2)

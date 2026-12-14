"""Durable execution state around the unmodified original evaluation functions.

Only the runner imports this module. No HTTP retry, prompt rewriting, model
parameter change, or replacement scoring implementation is provided here.
"""
from __future__ import annotations

import contextlib
import csv
import hashlib
import inspect
import importlib.metadata
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
import uuid
from types import SimpleNamespace


class ApiPause(BaseException):
    """Unwind native except-Exception loops without retrying an exhausted key."""
    def __init__(self, reason, status=None):
        self.reason, self.status = reason, status
        self.response = SimpleNamespace(status_code=status)
        super().__init__("API paused: " + reason + (f" (HTTP {status})" if status else ""))


def pause_reason(response=None, exc=None):
    response = response if response is not None else getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if status in (401, 402, 403, 429):
        return {"reason": "rate_limit_or_quota" if status == 429 else "quota_key_or_access", "http_status": status}
    error = None
    if response is not None:
        try:
            body = response.json()
            if isinstance(body, dict):
                error = body.get("error")
                if error is None and status is not None and status >= 400:
                    error = body
        except (ValueError, TypeError):
            pass
    if error is not None:
        text = json.dumps(error, ensure_ascii=False).lower()
        markers = ("quota", "insufficient_quota", "quota_exceeded", "insufficient_user_quota", "billing_hard_limit",
                   "invalid_api_key", "key_expired", "token_expired", "insufficient balance", "out of credits",
                   "quota exhausted", "quota exceeded", "không đủ số dư", "hết token", "hết quota", "余额不足")
        if any(marker in text for marker in markers):
            return {"reason": "provider_quota_or_key_error", "http_status": status}
    if exc is not None and "chưa cấu hình openai_api_key" in str(exc).lower():
        return {"reason": "missing_api_key", "http_status": None}
    return None


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(encoded(value).encode("utf-8")).hexdigest()


def pack(value):
    """Preserve tuple/list and integer dictionary keys in retrieval/BERT outputs."""
    if isinstance(value, dict):
        return {"type": "dict", "items": [[pack(k), pack(v)] for k, v in value.items()]}
    if isinstance(value, tuple):
        return {"type": "tuple", "items": [pack(v) for v in value]}
    if isinstance(value, list):
        return {"type": "list", "items": [pack(v) for v in value]}
    if value is None or type(value) in (str, int, float, bool):
        return {"type": "scalar", "value": value}
    raise TypeError("Unsupported local checkpoint result type: " + type(value).__name__)


def unpack(value):
    kind = value["type"]
    if kind == "dict":
        return {unpack(k): unpack(v) for k, v in value["items"]}
    if kind == "tuple":
        return tuple(unpack(v) for v in value["items"])
    if kind == "list":
        return [unpack(v) for v in value["items"]]
    return value["value"]


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        if os.name != "nt":
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def atomic_json(path, value):
    atomic_bytes(path, (encoded(value) + "\n").encode("utf-8"))


class RunLock:
    """OS lock releases automatically even after process termination."""
    def __init__(self, path):
        self.path = Path(path)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+b")
        if self.stream.tell() == 0:
            self.stream.write(b"0")
            self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.stream.close()
            raise RuntimeError("This stage is already locked by another runner") from None
        return self

    def __exit__(self, *args):
        self.stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
        self.stream.close()


class Store:
    def __init__(self, path, identity, allow_threads=False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=30, check_same_thread=not allow_threads)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS samples (
                key TEXT PRIMARY KEY, completed INTEGER NOT NULL, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS sample_history (
                id INTEGER PRIMARY KEY, key TEXT, completed INTEGER, value TEXT, created REAL);
            CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY, sample TEXT, ordinal INTEGER, signature TEXT,
                response TEXT NOT NULL, elapsed REAL, active INTEGER NOT NULL, created REAL);
            CREATE INDEX IF NOT EXISTS call_lookup ON calls(sample,ordinal,active);
            CREATE TABLE IF NOT EXISTS steps (
                id INTEGER PRIMARY KEY, sample TEXT, name TEXT, ordinal INTEGER,
                signature TEXT, end_ordinal INTEGER, value TEXT, active INTEGER, created REAL);
            CREATE TABLE IF NOT EXISTS errors (
                id INTEGER PRIMARY KEY, sample TEXT, ordinal INTEGER, kind TEXT,
                http_status INTEGER, created REAL);
        """)
        expected = digest(identity)
        old = self.get("identity_hash")
        if old is not None and old != expected:
            self.db.close()
            raise ValueError("Checkpoint identity mismatch: source/data/model/config changed; use a new run")
        with self.db:
            self.put("identity_hash", expected)
            self.put("identity", identity)

    def get(self, key, default=None):
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def put(self, key, value):
        self.db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, encoded(value)))

    def phase(self, value):
        with self.db:
            self.put("phase", value)

    def records(self, complete_only=True):
        sql = "SELECT key,value FROM samples" + (" WHERE completed=1" if complete_only else "")
        return {key: json.loads(value) for key, value in self.db.execute(sql)}

    def sample(self, key, value, complete):
        value = encoded(value)
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO samples VALUES (?,?,?)", (key, int(complete), value))
            self.db.execute("INSERT INTO sample_history(key,completed,value,created) VALUES (?,?,?,?)",
                            (key, int(complete), value, time.time()))

    def lookup(self, sample, ordinal, signature):
        row = self.db.execute("SELECT signature,response FROM calls WHERE sample=? AND ordinal=? AND active=1 ORDER BY id DESC LIMIT 1",
                              (sample, ordinal)).fetchone()
        if row and row[0] == signature:
            return True, row[1]
        if row is None:
            return False, None
        # A changed date/prompt/branch invalidates the subsequent partial chain.
        with self.db:
            self.db.execute("UPDATE calls SET active=0 WHERE sample=? AND ordinal>=? AND active=1",
                            (sample, ordinal))
            self.db.execute("UPDATE steps SET active=0 WHERE sample=? AND ordinal>=? AND active=1",
                            (sample, ordinal))
        return False, None

    def step_lookup(self, sample, name, ordinal, signature):
        row = self.db.execute("SELECT signature,end_ordinal,value FROM steps WHERE sample=? AND name=? AND ordinal=? AND active=1 ORDER BY id DESC LIMIT 1",
                              (sample, name, ordinal)).fetchone()
        if row and row[0] == signature:
            return True, row[1], unpack(json.loads(row[2]))
        if row:
            with self.db:
                self.db.execute("UPDATE calls SET active=0 WHERE sample=? AND ordinal>=?", (sample, ordinal))
                self.db.execute("UPDATE steps SET active=0 WHERE sample=? AND ordinal>=?", (sample, ordinal))
        return False, None, None

    def step(self, sample, name, ordinal, signature, end_ordinal, value):
        value = encoded(pack(value))
        with self.db:
            self.db.execute("INSERT INTO steps(sample,name,ordinal,signature,end_ordinal,value,active,created) VALUES (?,?,?,?,?,?,1,?)",
                            (sample, name, ordinal, signature, end_ordinal, value, time.time()))

    def response(self, sample, ordinal, signature, value, elapsed):
        with self.db:
            self.db.execute("INSERT INTO calls(sample,ordinal,signature,response,elapsed,active,created) VALUES (?,?,?,?,?,1,?)",
                            (sample, ordinal, signature, value, elapsed, time.time()))

    def error(self, sample, ordinal, exc):
        status = getattr(getattr(exc, "response", None), "status_code", None)
        with self.db:
            self.db.execute("INSERT INTO errors(sample,ordinal,kind,http_status,created) VALUES (?,?,?,?,?)",
                            (sample, ordinal, type(exc).__name__, status, time.time()))

    def close(self):
        self.db.close()


def read_progress(path):
    """Read-only; never creates a missing database or claims a log is a checkpoint."""
    path = Path(path)
    if not path.exists():
        return None
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
    try:
        rows = dict(db.execute("SELECT key,value FROM meta"))
        completed = db.execute("SELECT COUNT(*) FROM samples WHERE completed=1").fetchone()[0]
        failed = db.execute("SELECT COUNT(*) FROM samples WHERE completed=0").fetchone()[0]
        calls = db.execute("SELECT COUNT(*) FROM calls WHERE active=1").fetchone()[0]
        steps = db.execute("SELECT COUNT(*) FROM steps WHERE active=1").fetchone()[0]
        errors = db.execute("SELECT COUNT(*) FROM errors").fetchone()[0]
        return {"completed": completed, "failed": failed, "saved_calls": calls, "saved_local_steps": steps, "errors_all_attempts": errors,
                "phase": json.loads(rows.get("phase", '"prepared"')),
                "total": json.loads(rows.get("total", "0"))}
    finally:
        db.close()


def lineage(root, run, settings):
    """Explicit public configuration only. Never serializes Settings or .env."""
    root, run = Path(root), Path(run)
    files = []
    for folder in (root / "source", root / "dataset"):
        for p in folder.rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts:
                if folder.name == "source" and p.suffix not in {".py", ".yaml", ".yml", ".json", ".sql"}:
                    continue
                files.append(p)
    for name in ("Agentic_RAG/eval/eval_planner.py", "Agentic_RAG/eval/planner_eval_dataset.json",
                 "Eval_Retrieval/eval_retrieval_llm_judge.py", "Eval_Retrieval/retrieval_eval_dataset.json",
                 "Eval_System/eval_system.py", "Eval_System/eval_system_dataset.csv"):
        files.append(root / "source_research" / name)
    files.append(root / "requirements.txt")
    hashes = {p.relative_to(root).as_posix(): file_hash(p) for p in files}
    model_files = {}
    for variable in ("HF_HUB_CACHE", "HF_MODULES_CACHE"):
        folder = Path(os.environ[variable])
        for p in folder.rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts and ".locks" not in p.parts:
                model_files[variable + "/" + p.relative_to(folder).as_posix()] = file_hash(p)
    public = ["LLM_PROVIDER", "OPENAI_BASE_URL", "OPENAI_MODEL", "MODEL_EMBEDDING", "MODEL_EXTRACT",
              "TOKENIZER", "RERANK", "MAX_LENGTH", "STRIDE", "N_BEST", "MAX_ANSWER_LENGTH", "DEVICE",
              "MAX_ITERATIONS", "GRADER_THRESHOLD", "HALLUCINATION_CHECK_ENABLED", "URL_QDRANT_LOCAL",
              "EXIST_COLLECTION_NAME", "YAML_PATH", "PATH_INFOR"]
    result = {"schema": 1, "files": hashes, "model_files": model_files,
              "settings": {name: getattr(settings, name) for name in public},
              "options": {"planner_repeat": 1, "retrieval_filter": True, "system_web": False, "system_sample": 0}}
    result["python"] = list(sys.version_info[:2])
    result["packages"] = {name: importlib.metadata.version(name) for name in (
        "torch", "transformers", "sentence-transformers", "langchain-core", "langchain-aws",
        "langchain-huggingface", "langchain-qdrant", "qdrant-client", "pyvi", "peft",
        "numpy", "pandas", "scikit-learn", "rouge-score")}
    index = run / "git_index_manifest.json"
    if index.exists():
        result["git_index_manifest_sha256"] = file_hash(index)
    return result


ATTRS = {
    "planner": ("DATASET_PATH", "CACHE_PATH", "REPORT_PATH", "records"),
    "retrieval": ("DATASET", "CACHE", "REPORT", "rows"),
    "system": ("DATASET", "CACHE", "REPORT", "rows"),
}


class Execution:
    def __init__(self, run, stage, module, identity, stop_on_quota=False, store=None):
        self.run, self.stage, self.module = Path(run), stage, module
        self.dataset_attr, self.cache_attr, self.report_attr, self.rows_name = ATTRS[stage]
        self.dataset_path = Path(getattr(module, self.dataset_attr))
        self.cache_path = Path(getattr(module, self.cache_attr))
        self.report_path = Path(getattr(module, self.report_attr))
        if stage == "system":
            with self.dataset_path.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                self.fields = reader.fieldnames
                self.dataset = list(reader)
        else:
            self.dataset = json.loads(self.dataset_path.read_text(encoding="utf-8"))
        self.keys = [f"{i:06d}:{digest(row)}" for i, row in enumerate(self.dataset)]
        identity = {"pipeline": identity, "stage": stage, "dataset": file_hash(self.dataset_path)}
        if store is not None and store.get("identity_hash") != digest(identity):
            raise ValueError("Shared checkpoint identity mismatch")
        self.store = store if store is not None else Store(self.run / "checkpoints" / (stage + ".sqlite3"), identity)
        with self.store.db:
            self.store.put("total", len(self.dataset))
        self.current = None
        self.ordinal = 0
        self.had_error = False
        self.replayed = 0
        self.fresh = 0
        self.partial_replayed = set()
        self.stop_on_quota = stop_on_quota

    def guard_pause(self):
        flag = self.run / "quota_pause.json"
        if self.stop_on_quota and flag.exists():
            self.store.phase("paused_api_quota_or_key")
            raise ApiPause("shared_pause_marker")

    def pause(self, info, ordinal, record=True):
        self.had_error = True
        pause = ApiPause(info["reason"], info["http_status"])
        if record:
            self.store.error(self.current, ordinal, pause)
        notice = {**info, "stage": self.stage, "sample_key": self.current, "ordinal": ordinal,
                  "created_unix": time.time(), "action": "stopped_no_retry_waiting_for_key_or_quota"}
        atomic_json(self.run / "quota_pause.json", notice)
        with self.store.db:
            self.store.put("api_pause", notice)
        raise pause

    @contextlib.contextmanager
    def observe_quota(self, ordinal):
        if not self.stop_on_quota:
            yield
            return
        import httpx
        original = httpx.post

        def post(*args, **kwargs):
            response = original(*args, **kwargs)
            info = pause_reason(response=response)
            if info:
                self.pause(info, ordinal)
            return response

        httpx.post = post
        try:
            yield
        finally:
            httpx.post = original

    def select(self, key):
        self.current, self.ordinal, self.had_error = key, 0, False

    def ordered_records(self):
        rows = self.store.records()
        return [rows[key] for key in self.keys if key in rows]

    def export(self):
        rows = self.ordered_records()
        if self.stage == "system":
            fields = ["domain", "question", "answer", "system_answer", "plan_intent", "plan_tool", "n_references", "latency_ms"]
            stream = io.StringIO(newline="")
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            data = stream.getvalue().encode("utf-8")
        else:
            data = (encoded(rows) + "\n").encode("utf-8")
        atomic_bytes(self.run / "checkpoints" / (self.stage + (".raw.csv" if self.stage == "system" else ".raw.json")), data)
        atomic_bytes(self.cache_path, data)
        return rows

    def import_legacy_retrieval(self, rows, error_ids=()):
        """Explicit audited import, never infer success from judged=[] or a log."""
        if self.stage != "retrieval":
            raise ValueError("Legacy import is restricted to the audited retrieval cache")
        by_id = {row["id"]: (key, row) for key, row in zip(self.keys, self.dataset)}
        if len(by_id) != len(self.dataset):
            raise ValueError("Duplicate legacy IDs")
        accepted = []
        for row in rows:
            key, gold = by_id[row["id"]]
            if row["id"] in error_ids:
                raise ValueError("Legacy row has a logged failure")
            for field in ("domain", "query", "has_entities", "gold_sohieu", "gold_article"):
                if row.get(field) != gold.get(field):
                    raise ValueError("Legacy row does not match the original dataset")
            judged = row.get("judged")
            if not isinstance(judged, list) or not 1 <= len(judged) <= 5:
                raise ValueError("Ambiguous legacy judgments; review required")
            if any(type(j.get("relevant")) is not bool for j in judged):
                raise ValueError("Invalid legacy relevance value")
            accepted.append((key, row))
        # Validate the entire import before committing any row.
        for key, row in accepted:
            if key not in self.store.records():
                self.store.sample(key, row, True)
        with self.store.db:
            self.store.put("legacy_import", {"count": len(accepted), "input_sha256": digest(rows)})
        return len(accepted)

    def model_factory(self, original):
        from langchain_core.messages import HumanMessage, convert_to_openai_messages
        from langchain_core.runnables import RunnableLambda
        signature = inspect.signature(original)
        execution = self

        def factory(instance, *args, **kwargs):
            try:
                bound = signature.bind(instance, *args, **kwargs)
                bound.apply_defaults()
                parameters = {k: v for k, v in bound.arguments.items() if k != "self"}
                model = original(instance, *args, **kwargs)
            except Exception as exc:
                execution.had_error = True
                execution.store.error(execution.current, execution.ordinal, exc)
                info = pause_reason(exc=exc)
                if execution.stop_on_quota and info:
                    execution.pause(info, execution.ordinal, record=False)
                raise

            def invoke(prompt, config=None):
                execution.guard_pause()
                if execution.current is None:
                    raise RuntimeError("LLM call outside the active evaluation sample")
                messages = prompt.to_messages() if hasattr(prompt, "to_messages") else prompt
                if isinstance(messages, str):
                    messages = [HumanMessage(content=messages)]
                request_hash = digest({"parameters": parameters, "messages": convert_to_openai_messages(messages)})
                ordinal = execution.ordinal
                execution.ordinal += 1
                hit, value = execution.store.lookup(execution.current, ordinal, request_hash)
                if hit:
                    execution.replayed += 1
                    execution.partial_replayed.add(execution.current)
                    with execution.store.db:
                        saved = set(execution.store.get("partial_replay_samples", []))
                        execution.store.put("partial_replay_samples", sorted(saved | {execution.current}))
                    return value
                start = time.perf_counter()
                try:
                    with execution.observe_quota(ordinal):
                        value = model.invoke(prompt, config=config)
                    if not isinstance(value, str):
                        raise TypeError("This checkpoint adapter requires the selected text-returning API provider")
                except Exception as exc:
                    execution.had_error = True
                    execution.store.error(execution.current, ordinal, exc)
                    info = pause_reason(exc=exc)
                    if execution.stop_on_quota and info:
                        execution.pause(info, ordinal, record=False)
                    raise
                execution.store.response(execution.current, ordinal, request_hash, value, time.perf_counter() - start)
                execution.fresh += 1
                return value

            return RunnableLambda(invoke)

        return factory

    @contextlib.contextmanager
    def calls(self, generator_class):
        original = generator_class._make_model
        generator_class._make_model = self.model_factory(original)
        try:
            yield
        finally:
            generator_class._make_model = original

    def valid(self, row):
        if self.had_error:
            return False
        if self.stage == "planner":
            return row.get("prediction", {}).get("error") is None
        if self.stage == "system":
            answer = row.get("system_answer")
            return isinstance(answer, str) and bool(answer.strip()) and row.get("plan_tool") != "ERROR"
        # Zero retrieved documents without an API exception is a real result.
        return isinstance(row.get("judged"), list)

    def local(self, name, function, fields):
        signature = inspect.signature(function)

        def invoke(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            request = digest({k: bound.arguments[k] for k in fields})
            start = self.ordinal
            hit, end, value = self.store.step_lookup(self.current, name, start, request)
            if hit:
                self.ordinal = end
                self.replayed += end - start
                self.partial_replayed.add(self.current)
                with self.store.db:
                    old = set(self.store.get("partial_replay_samples", []))
                    self.store.put("partial_replay_samples", sorted(old | {self.current}))
                return value
            try:
                value = function(*args, **kwargs)
            except Exception as exc:
                self.had_error = True
                self.store.error(self.current, start, exc)
                raise
            if not self.had_error:
                self.store.step(self.current, name, start, request, self.ordinal, value)
            return value

        return invoke

    @contextlib.contextmanager
    def local_steps(self):
        if self.stage == "retrieval":
            original = self.module._retrieve_top5
            self.module._retrieve_top5 = self.local("retrieval_top5", original, ("query", "entities", "use_filter"))
            try:
                yield
            finally:
                self.module._retrieve_top5 = original
        elif self.stage == "system":
            original = self.module._build_orchestrator

            def build():
                orch = original()
                if hasattr(orch, "_retrieve_and_rerank"):
                    orch._retrieve_and_rerank = self.local("rag_retrieve_rerank", orch._retrieve_and_rerank, ("query", "entities"))
                if hasattr(orch, "extract_utils"):
                    orch.extract_utils.predict = self.local("bert_extract", orch.extract_utils.predict, ("contexts", "question"))
                return orch

            self.module._build_orchestrator = build
            try:
                yield
            finally:
                self.module._build_orchestrator = original
        else:
            yield

    def predict(self, generator_class, indices=None):
        self.guard_pause()
        done = self.store.records()
        candidates = range(len(self.keys)) if indices is None else indices
        indices = [i for i in candidates if self.keys[i] not in done]
        if not indices:
            return self.ordered_records()
        attempt = self.run / "checkpoints" / "attempts" / (self.stage + "_" + uuid.uuid4().hex)
        attempt.mkdir(parents=True)
        pending_path = attempt / self.dataset_path.name
        if self.stage == "system":
            stream = io.StringIO(newline="")
            writer = csv.DictWriter(stream, fieldnames=self.fields)
            writer.writeheader()
            writer.writerows(self.dataset[i] for i in indices)
            atomic_bytes(pending_path, stream.getvalue().encode("utf-8"))
        else:
            atomic_json(pending_path, [self.dataset[i] for i in indices])
        pending_keys = [self.keys[i] for i in indices]
        self.select(pending_keys[0])
        cursor = 0
        target = self.module.run_predictions.__code__

        def trace(frame, event, arg):
            nonlocal cursor
            if frame.f_code is not target:
                return None
            rows = frame.f_locals.get(self.rows_name, [])
            # Observe completed native records after append, outside their try/except.
            while len(rows) > cursor:
                row = rows[cursor]
                self.store.sample(pending_keys[cursor], row, self.valid(row))
                cursor += 1
                self.export()
                print(f"[checkpoint:{self.stage}] {len(self.store.records())}/{len(self.dataset)} committed", flush=True)
                if cursor < len(pending_keys):
                    self.select(pending_keys[cursor])
                else:
                    self.current = None
            return trace

        old_trace = sys.gettrace()
        if old_trace is not None:
            raise RuntimeError("Run outside a Python debugger/tracer to capture native sample boundaries")
        old_dataset = getattr(self.module, self.dataset_attr)
        old_cache = getattr(self.module, self.cache_attr)
        setattr(self.module, self.dataset_attr, pending_path)
        setattr(self.module, self.cache_attr, attempt / self.cache_path.name)
        self.store.phase("inference")
        try:
            with self.calls(generator_class), self.local_steps():
                sys.settrace(trace)
                if self.stage == "planner":
                    self.module.run_predictions(repeat=1)
                elif self.stage == "retrieval":
                    self.module.run_predictions(limit=200, use_filter=True, resume=False)
                else:
                    self.module.run_predictions(limit=0, web=False, sample=0, resume=False)
        except BaseException as exc:
            self.store.phase("paused_api_quota_or_key" if isinstance(exc, ApiPause) else "interrupted")
            raise
        finally:
            sys.settrace(old_trace)
            setattr(self.module, self.dataset_attr, old_dataset)
            setattr(self.module, self.cache_attr, old_cache)
            self.current = None
            with self.store.db:
                partial = set(self.store.get("partial_replay_samples", [])) | self.partial_replayed
                self.store.put("partial_replay_samples", sorted(partial))
                self.store.put("latency_note", "Original elapsed_ms/latency_ms and metric formulas retained. Partial-sample replay has resume/cache overhead and is not fresh-run latency.")
            self.export()
        return self.ordered_records()

    def score(self):
        rows = self.ordered_records()
        if len(rows) != len(self.dataset):
            self.store.phase("incomplete")
            raise RuntimeError(f"Only {len(rows)}/{len(self.dataset)} completed samples; resume pending/failed samples before final scoring")
        if self.store.get("phase") == "completed" and self.report_path.exists():
            if (file_hash(self.report_path) == self.store.get("report_sha256")
                    and self.cache_path.exists()
                    and file_hash(self.cache_path) == self.store.get("cache_sha256")):
                return json.loads(self.report_path.read_text(encoding="utf-8"))
        self.store.phase("scoring")
        scratch = self.run / "checkpoints" / "attempts" / ("score_" + self.stage + "_" + uuid.uuid4().hex)
        scratch.mkdir(parents=True)
        old_cache = getattr(self.module, self.cache_attr)
        score_cache = scratch / self.cache_path.name
        setattr(self.module, self.cache_attr, score_cache)
        try:
            if self.stage == "planner":
                report = self.module.score(rows, self.dataset, rewrite_sim=True)
            elif self.stage == "retrieval":
                report = self.module.score(rows)
            else:
                # Always score raw records, never re-merge an already scored CSV.
                report = self.module.score(self.module.pd.DataFrame(rows))
                atomic_bytes(self.cache_path, score_cache.read_bytes())
            if self.stage != "system":
                atomic_json(self.cache_path, rows)
            atomic_json(self.report_path, report)
            with self.store.db:
                self.store.put("report_sha256", file_hash(self.report_path))
                self.store.put("cache_sha256", file_hash(self.cache_path))
                self.store.put("phase", "completed")
            return report
        finally:
            setattr(self.module, self.cache_attr, old_cache)

    def close(self):
        self.store.close()

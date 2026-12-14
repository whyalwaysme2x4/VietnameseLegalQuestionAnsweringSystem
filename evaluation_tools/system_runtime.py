"""Native System orchestration with durable, disjoint dataset partitions."""
from __future__ import annotations

import contextlib
import copy
import csv
import functools
import io
import json
from pathlib import Path
import time
import uuid

from evaluation_tools.checkpoint_runtime import (
    atomic_bytes, atomic_json, digest, encoded, file_hash,
)
from evaluation_tools.parallel_runtime import ACTIVE, ConcurrentExecution, SharedStore, synchronized
from evaluation_tools.retrieval_runtime import SharedRetrievalPipeline

RANGES = {1: (1, 222), 2: (223, 472), 3: (473, 722)}
FIELDS = ["domain", "question", "answer", "system_answer", "plan_intent", "plan_tool", "n_references", "latency_ms"]


def partition(dataset_path, part):
    with Path(dataset_path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 722 or part not in RANGES:
        raise ValueError("System partitions require the unchanged 722-row dataset and part 1, 2 or 3")
    first, last = RANGES[part]
    keys = [f"{i:06d}:{digest(row)}" for i, row in enumerate(rows)]
    return {"schema": 1, "part": part, "first": first, "last": last,
            "count": last - first + 1, "full_total": len(rows),
            "dataset_sha256": file_hash(dataset_path), "keys": keys[first-1:last]}


class SystemStore(SharedStore):
    def __init__(self, path, identity, scope):
        super().__init__(path, identity)
        previous = self.get("partition")
        if previous is not None and previous != scope:
            self.close()
            raise ValueError("System checkpoint belongs to a different partition")
        with self.db:
            self.put("partition", scope)
            self.db.execute("""CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY, sample TEXT, attempt TEXT, frame INTEGER,
                payload TEXT, created REAL)""")
        allowed = set(scope["keys"])
        with self.lock:
            for table, column in (("samples", "key"), ("calls", "sample"), ("steps", "sample"), ("events", "sample")):
                if any(key not in allowed for (key,) in self.db.execute(f"SELECT DISTINCT {column} FROM {table}")):
                    self.close()
                    raise ValueError("Checkpoint contains samples outside its partition")

    @synchronized
    def event(self, sample, attempt, frame, payload):
        # Error messages can come from external systems. Do not persist their
        # uncontrolled strings in this new audit table.
        if payload.get("type") == "error":
            payload = {"type": "error", "agent": payload.get("agent"), "message": "runtime_error_redacted"}
        with self.db:
            self.db.execute("INSERT INTO events(sample,attempt,frame,payload,created) VALUES (?,?,?,?,?)",
                            (sample, attempt, frame, encoded(payload), time.time()))


class LockedEmbedding:
    def __init__(self, embedding, owner):
        self.embedding, self.owner = embedding, owner
    def __getattr__(self, name):
        value = getattr(self.embedding, name)
        return self.owner.locked(value) if name in ("embed_query", "embed_documents") else value


class SharedSystemPipeline(SharedRetrievalPipeline):
    def __init__(self, orchestrator):
        super().__init__((orchestrator.settings, orchestrator.generator,
                          orchestrator.qdrant_utils, orchestrator.rerank_utils))
        import threading
        self.local_lock = threading.RLock()
        self.base = orchestrator

    def locked(self, function):
        @functools.wraps(function)
        def call(*args, **kwargs):
            execution = ACTIVE.get()
            if execution is None:
                raise RuntimeError("Local System inference outside sample context")
            while not self.local_lock.acquire(timeout=0.25):
                execution.guard_pause()
            try:
                execution.guard_pause()
                return function(*args, **kwargs)
            finally:
                self.local_lock.release()
        return call

    def clone(self):
        # Native control flow remains on the original class. Only per-worker
        # wrapper/intro state is copied; weights/search resources are shared.
        orch = copy.copy(self.base)
        orch.planner, orch.grader, orch.checker = (copy.copy(getattr(self.base, name))
                                                 for name in ("planner", "grader", "checker"))
        orch.generator = self.parts[1]
        orch._intro_corpus, orch._intro_embeddings = None, None
        orch.extract_utils = copy.copy(self.base.extract_utils)
        orch.extract_utils.predict = self.locked(self.base.extract_utils.predict)
        if getattr(self.base, "embedding", None) is not None:
            orch.embedding = copy.copy(self.base.embedding)
            orch.embedding.embeddings_bkai = LockedEmbedding(self.base.embedding.embeddings_bkai, self)
        original_retrieve = orch._retrieve_and_rerank
        @functools.wraps(original_retrieve)
        def retrieve(*args, **kwargs):
            return self.retrieve(original_retrieve, *args, **kwargs)
        orch._retrieve_and_rerank = retrieve
        original_run = orch.run
        @functools.wraps(original_run)
        def run(*args, **kwargs):
            attempt = uuid.uuid4().hex
            for index, frame in enumerate(original_run(*args, **kwargs)):
                execution = ACTIVE.get()
                if execution is None:
                    raise RuntimeError("System event outside sample context")
                if frame.startswith("data: "):
                    try:
                        event = json.loads(frame[len("data: "):].strip())
                    except (ValueError, TypeError):
                        event = None
                    if isinstance(event, dict):
                        execution.store.event(execution.current, attempt, index, event)
                yield frame
        orch.run = run
        return orch


class SystemExecution(ConcurrentExecution):
    def __init__(self, *args, scope, **kwargs):
        self.scope = scope
        super().__init__(*args, **kwargs)
        if self.stage != "system" or set(scope["keys"]) != set(self.keys[scope["first"]-1:scope["last"]]):
            raise ValueError("System range does not match full-dataset sample keys")
        self.raw_path = self.cache_path.parent / "predictions.raw.csv"

    def predict(self, generator_class, indices=None):
        allowed = set(range(self.scope["first"]-1, self.scope["last"]))
        indices = sorted(allowed) if indices is None else list(indices)
        if len(set(indices)) != len(indices) or any(i not in allowed for i in indices):
            raise ValueError("Refusing duplicate or out-of-part System indices before any model call")
        return super().predict(generator_class, indices=indices)

    def export(self):
        with self.export_lock:
            rows = self.ordered_records()
            stream = io.StringIO(newline="")
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
            data = stream.getvalue().encode("utf-8")
            atomic_bytes(self.raw_path, data)
            if self.store.get("phase") != "part_completed" or not self.cache_path.exists():
                atomic_bytes(self.cache_path, data)
            return rows

    def score_part(self):
        records = self.store.records()
        if set(records) != set(self.scope["keys"]):
            raise RuntimeError("Partition is incomplete; no final partition report")
        if (self.store.get("phase") == "part_completed" and self.report_path.exists()
                and self.cache_path.exists() and file_hash(self.report_path) == self.store.get("report_sha256")
                and file_hash(self.cache_path) == self.store.get("cache_sha256")):
            return json.loads(self.report_path.read_text(encoding="utf-8"))
        self.store.phase("scoring_part")
        scratch = self.run / "checkpoints/attempts" / ("score_system_part_" + uuid.uuid4().hex)
        scratch.mkdir(parents=True)
        old_cache = self.module.CACHE
        self.module.CACHE = scratch / "scored.csv"
        try:
            # No metric reimplementation and no re-merge of a scored CSV.
            report = self.module.score(self.module.pd.DataFrame(self.ordered_records()))
            atomic_bytes(self.cache_path, self.module.CACHE.read_bytes())
            atomic_json(self.report_path, report)
            with self.store.db:
                self.store.put("report_sha256", file_hash(self.report_path))
                self.store.put("cache_sha256", file_hash(self.cache_path))
                self.store.put("phase", "part_completed")
            return report
        finally:
            self.module.CACHE = old_cache

    def bundle(self):
        records = self.store.records()
        if set(records) != set(self.scope["keys"]):
            raise RuntimeError("Cannot export a completed-part bundle with missing samples")
        value = {"schema": 1, "partition": self.scope,
                 "pipeline_identity": self.store.get("identity")["pipeline"],
                 "samples": [{"key": key, "record": records[key]} for key in self.scope["keys"]]}
        atomic_json(self.cache_path.parent / "completed_bundle.json", value)
        return value


def merge_bundles(dataset_path, bundles, *, allow_provider_difference=False):
    if len(bundles) != len(RANGES):
        raise ValueError("All three completed parts (222 + 250 + 250) are required")
    by_part = {b["partition"]["part"]: b for b in bundles}
    if set(by_part) != set(RANGES):
        raise ValueError("Require exactly parts 1, 2 and 3, without duplicate parts")
    baseline = copy.deepcopy(by_part[1]["pipeline_identity"])
    provider_difference = False
    if allow_provider_difference:
        baseline.get("settings", {}).pop("OPENAI_BASE_URL", None)
    for part in sorted(RANGES):
        other = copy.deepcopy(by_part[part]["pipeline_identity"])
        provider_difference |= (by_part[1]["pipeline_identity"].get("settings", {}).get("OPENAI_BASE_URL")
                                != other.get("settings", {}).get("OPENAI_BASE_URL"))
        if allow_provider_difference:
            other.get("settings", {}).pop("OPENAI_BASE_URL", None)
        if baseline != other:
            raise ValueError("Parts have different source/data/model/config lineage; cannot silently merge")
    result = []
    with Path(dataset_path).open(encoding="utf-8", newline="") as stream:
        dataset = list(csv.DictReader(stream))
    for part in sorted(RANGES):
        bundle, scope = by_part[part], partition(dataset_path, part)
        if bundle["partition"] != scope:
            raise ValueError("Partition manifest differs from the original full dataset")
        samples = bundle["samples"]
        mapped = {sample["key"]: sample["record"] for sample in samples}
        if len(mapped) != len(samples) or set(mapped) != set(scope["keys"]):
            raise ValueError("Missing, duplicate or out-of-range sample keys")
        for offset, key in enumerate(scope["keys"], scope["first"]-1):
            row = mapped[key]
            if any(str(row.get(field, "")) != dataset[offset][field] for field in ("domain", "question", "answer")):
                raise ValueError("Prediction is attached to the wrong original dataset row")
            if not isinstance(row.get("system_answer"), str) or not row["system_answer"].strip() or row.get("plan_tool") == "ERROR":
                raise ValueError("Invalid/uncompleted sample in bundle")
            result.append(row)
    return result, {"full_total": 722, "parts": [by_part[p]["partition"] for p in sorted(RANGES)],
                    "provider_difference": provider_difference,
                    "pipeline_identities": [by_part[p]["pipeline_identity"] for p in sorted(RANGES)]}

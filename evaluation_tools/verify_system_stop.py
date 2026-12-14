"""Read-only verification of stopped System checkpoints and their snapshot."""
import argparse
import contextlib
import csv
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation_tools.checkpoint_runtime import RunLock, atomic_json, digest, file_hash, unpack
from evaluation_tools.system_runtime import partition


def verify(run):
    run = Path(run)
    state = json.loads((run / "system_status.json").read_text(encoding="utf-8"))
    if state["state"] not in ("paused_system_part", "paused_api_quota_or_key") or state["api_gate"]["in_flight"]:
        raise ValueError("System has not finished draining")
    snapshot = Path(state["snapshot"])
    with contextlib.ExitStack() as locks:
        for name in ("parallel_coordinator", "planner", "retrieval", "system"):
            locks.enter_context(RunLock(run / "checkpoints" / (name + ".lock")))
        databases = {}
        for path in sorted((run / "checkpoints").glob("*.sqlite3")):
            backup = snapshot / path.name
            if not backup.is_file():
                raise ValueError("Missing snapshot database: " + path.name)
            with contextlib.closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)) as current, \
                 contextlib.closing(sqlite3.connect(backup.resolve().as_uri()+"?mode=ro", uri=True)) as saved:
                if current.execute("PRAGMA integrity_check").fetchone()[0] != "ok" or saved.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise ValueError("SQLite integrity failure")
                tables = [r[0] for r in current.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
                counts = {}
                for table in tables:
                    # Table names come only from SQLite's local schema.
                    a = list(current.execute(f'SELECT * FROM "{table}" ORDER BY rowid'))
                    b = list(saved.execute(f'SELECT * FROM "{table}" ORDER BY rowid'))
                    if digest(a) != digest(b):
                        raise ValueError("Snapshot differs: " + path.name + "/" + table)
                    counts[table] = len(a)
                databases[path.name] = {"integrity": "ok", "snapshot_rows_identical": True, "table_counts": counts}
        scope = partition(ROOT / "source_research/Eval_System/eval_system_dataset.csv", 1)
        allowed = set(scope["keys"])
        with (ROOT / "source_research/Eval_System/eval_system_dataset.csv").open(encoding="utf-8",newline="") as f:
            dataset = list(csv.DictReader(f))
        with contextlib.closing(sqlite3.connect((run / "checkpoints/system_part1.sqlite3").resolve().as_uri()+"?mode=ro",uri=True)) as db:
            if json.loads(db.execute("SELECT value FROM meta WHERE key='partition'").fetchone()[0]) != scope:
                raise ValueError("Part1 manifest changed")
            completed, failed = [], []
            for key, done, value in db.execute("SELECT key,completed,value FROM samples"):
                if key not in allowed:
                    raise ValueError("Sample outside selected partition")
                row = json.loads(value); index = int(key.split(":")[0])
                if any(str(row.get(field,"")) != dataset[index][field] for field in ("domain","question","answer")):
                    raise ValueError("Dataset/record mapping mismatch")
                if done and (not isinstance(row.get("system_answer"),str) or not row["system_answer"].strip()):
                    raise ValueError("Blank prediction falsely marked completed")
                (completed if done else failed).append(index+1)
            for table in ("calls","steps","events","errors"):
                if any(key not in allowed for (key,) in db.execute(f"SELECT DISTINCT sample FROM {table}")):
                    raise ValueError("Checkpoint data outside selected partition")
            duplicate = list(db.execute("SELECT sample,ordinal,COUNT(*) FROM calls WHERE active=1 GROUP BY sample,ordinal HAVING COUNT(*)>1"))
            if duplicate:
                raise ValueError("Duplicate active model calls")
            for name, value in db.execute("SELECT name,value FROM steps WHERE active=1"):
                decoded = unpack(json.loads(value))
                if name == "bert_extract" and isinstance(decoded,dict) and any(type(k) is not int for k in decoded):
                    raise ValueError("BERT/citation index changed type")
            for (payload,) in db.execute("SELECT payload FROM events"):
                if not isinstance(json.loads(payload),dict):
                    raise ValueError("Invalid event JSON")
        manifest = json.loads((run / "before_checkpoint_changes.json").read_text(encoding="utf-8"))
        changed = [name for name, info in manifest.items() if not (ROOT/name).is_file() or file_hash(ROOT/name) != info["sha256"]]
        if changed:
            raise ValueError("Protected source/data/report files changed")
        return {"stopped_and_all_locks_released":True,"in_flight":0,"snapshot":str(snapshot),
                "databases":databases,"part1_completed":len(completed),"part1_remaining":scope["count"]-len(completed),
                "part1_failed_positions":sorted(failed),"active_duplicate_calls":0,
                "mapping_and_typed_local_steps":"ok","protected_files":len(manifest),"changed_protected_files":changed}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-dir",type=Path,default=ROOT/"runs/gpt6sol_20261211")
    args=parser.parse_args()
    result=verify(args.run_dir)
    atomic_json(args.run_dir/"system_user_stop_verification.json",result)
    print(json.dumps(result))

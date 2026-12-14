"""Isolated Sonnet formatting experiment, replaying audited upstream work."""
from pathlib import Path
import copy
import json
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation_tools import claude55_refusal10 as runner
from evaluation_tools.checkpoint_runtime import atomic_json, digest, file_hash
from evaluation_tools.sonnet_generator_compat import generator_output

OLD = runner.RUN
RUN = ROOT / 'runs/claude_sonnet55_compat_refusal10_20261213'
original_lineage = runner.lineage
OriginalStore = runner.SystemStore


def lineage(*args, **kwargs):
    value = original_lineage(*args, **kwargs)
    value['generator_response_adapter'] = {
        'policy': 'strict_answer_key_json_or_one_complete_json_code_fence',
        'helper_sha256': file_hash(ROOT / 'evaluation_tools/sonnet_generator_compat.py'),
        'bootstrap_sha256': file_hash(Path(__file__)),
        'upstream_replay': 'only same-model pre-Generator calls ordinal0..4 and steps ending<=5',
    }
    return value


def seed(store, old_path, identity, scope):
    """Copy upstream records only; source DB remains read-only and unchanged."""
    if store.get('upstream_import') is not None:
        return
    old = sqlite3.connect(old_path.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        assert old.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        metadata = {k: json.loads(v) for k, v in old.execute('select key,value from meta')}
        expected = copy.deepcopy(identity)
        expected['pipeline'].pop('generator_response_adapter')
        assert metadata['identity'] == expected, 'Unrelated upstream identity difference'
        assert metadata['partition'] == scope
        assert old.execute('select count(*) from samples where completed=1').fetchone()[0] == 0
        calls = old.execute('select sample,ordinal,signature,response,elapsed,active,created from calls where active=1 order by ordinal').fetchall()
        assert not calls or [row[1] for row in calls] == list(range(5))
        steps = old.execute('select sample,name,ordinal,signature,end_ordinal,value,active,created from steps where active=1').fetchall()
        assert all(row[2] < 5 and row[4] <= 5 for row in steps)
        assert all(row[0] in scope['keys'] for row in calls + steps)
        receipt = {'source': str(old_path.relative_to(ROOT)), 'source_integrity': 'ok',
                   'calls': len(calls), 'steps': len(steps),
                   'calls_digest': digest(calls), 'steps_digest': digest(steps),
                   'completed_samples_imported': 0, 'generator_outputs_imported': 0}
        with store.db:
            assert store.db.execute('select count(*) from calls').fetchone()[0] == 0
            store.db.executemany('insert into calls(sample,ordinal,signature,response,elapsed,active,created) values (?,?,?,?,?,?,?)', calls)
            store.db.executemany('insert into steps(sample,name,ordinal,signature,end_ordinal,value,active,created) values (?,?,?,?,?,?,?,?)', steps)
            store.put('upstream_import', receipt)
        atomic_json(store.path.parent / 'upstream_import.json', receipt)
    finally:
        old.close()


def store_factory(path, identity, scope):
    store = OriginalStore(path, identity, scope)
    try:
        seed(store, OLD / Path(path).relative_to(RUN), identity, scope)
        return store
    except BaseException:
        store.close()
        raise


def main():
    runner.RUN = RUN
    runner.lineage = lineage
    runner.SystemStore = store_factory
    runner.schema_wrapper = lambda: generator_output
    runner.main()


if __name__ == '__main__':
    main()

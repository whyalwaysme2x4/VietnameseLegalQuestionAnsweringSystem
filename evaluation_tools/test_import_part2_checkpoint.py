"""Verify an actual exported checkpoint migration offline, preserving all work."""
import contextlib
import copy
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from evaluation_tools.import_part2_checkpoint import FOREIGN,FOREIGN_BUDGETS,prepare_import,compatible,MISSING
from evaluation_tools.retry_deferred_budgets import table_fingerprints
from evaluation_tools.system_runtime import SystemStore,partition

ROOT=Path(__file__).resolve().parents[1]


class Tests(unittest.TestCase):
    def identities(self):
        with contextlib.closing(sqlite3.connect(FOREIGN.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
            old=json.loads(db.execute("select value from meta where key='identity'").fetchone()[0])
        with contextlib.closing(sqlite3.connect((ROOT/'runs/sonnet55_laptop_part3_250_20261214/checkpoints/system_part3.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)) as db:
            new=json.loads(db.execute("select value from meta where key='identity'").fetchone()[0])
        return old,new
    def test_copy_preserves_all222_answers_calls_steps_and_scope(self):
        old,new=self.identities();scope=partition(ROOT/'source_research/Eval_System/eval_system_dataset.csv',2)
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'imported.sqlite3';prepare_import(path,new,scope);prepare_import(path,new,scope)
            store=SystemStore(path,new,scope)
            try:
                self.assertEqual(len(store.records()),222)
                self.assertEqual(sorted(int(k.split(':')[0])+1 for k in set(scope['keys'])-set(store.records())),MISSING)
                with contextlib.closing(sqlite3.connect(FOREIGN.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as source:
                    self.assertEqual(table_fingerprints(source),table_fingerprints(store.db))
                self.assertEqual(store.get('import_source_identity'),old)
            finally:store.close()
    def test_rejects_changed_scientific_inputs_and_unapproved_packages(self):
        old,new=self.identities();compatible(old,new)
        for mutate in ['model','source','package','budget']:
            a,b=copy.deepcopy(old),copy.deepcopy(new)
            if mutate=='model':b['pipeline']['settings']['OPENAI_MODEL']='different'
            if mutate=='source':b['pipeline']['files']['source/agent/orchestrator.py']='changed'
            if mutate=='package':b['pipeline']['packages']['transformers']='changed'
            if mutate=='budget':a['pipeline']['retry_budget_policy']['policy']['max_tokens_map']['600']=1
            with self.assertRaises(AssertionError):compatible(a,b)


if __name__=='__main__':unittest.main()

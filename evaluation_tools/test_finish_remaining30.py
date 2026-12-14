import contextlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from evaluation_tools import finish_remaining30 as controller
from evaluation_tools.checkpoint_runtime import atomic_json
from evaluation_tools.output_limit_defer import DeferredCases
from evaluation_tools.retry_deferred_budgets import table_fingerprints
from evaluation_tools.system_runtime import SystemStore


class Tests(unittest.TestCase):
    def setup_case(self,root,reason='missing_or_empty_content'):
        folder=root/'phase';folder.mkdir();scope={'keys':['000000:done','000152:retry'],'dataset_sha256':'fixture'}
        path=folder/'checkpoints/state.sqlite3';store=SystemStore(path,{'fixture':True},scope)
        store.sample('000000:done',{'system_answer':'untouched'},True)
        store.response('000152:retry',0,'paid','cached',1)
        before=table_fingerprints(store.db);store.close()
        registry=DeferredCases(folder,scope);registry.mark('000152:retry',1)
        registry.data['items']['000152:retry']['reason']=reason;atomic_json(registry.path,registry.data)
        return {'name':'fixture','folder':folder,'db':'state.sqlite3','positions':[153]},before
    def test_release_does_not_modify_scientific_tables_or_completed_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);phase,before=self.setup_case(root);task=root/'task';task.mkdir()
            with patch.object(controller,'TASK',task):controller.release_and_snapshot(phase,2)
            with contextlib.closing(sqlite3.connect(phase['folder']/'checkpoints/state.sqlite3')) as db:self.assertEqual(table_fingerprints(db),before)
            d=json.loads((phase['folder']/'deferred_questions.json').read_text());self.assertEqual(d['items']['000152:retry']['status'],'released_for_retry')
    def test_quota_error_cannot_be_released_as_an_empty_response(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);phase,before=self.setup_case(root,'quota_key_or_access');task=root/'task';task.mkdir()
            with patch.object(controller,'TASK',task),self.assertRaises(AssertionError):controller.release_and_snapshot(phase,2)
            d=json.loads((phase['folder']/'deferred_questions.json').read_text());self.assertEqual(d['items']['000152:retry']['status'],'deferred')
    def test_existing_quota_pause_stops_controller_before_any_retry(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);phase,_=self.setup_case(root);task=root/'task';task.mkdir()
            atomic_json(phase['folder']/'quota_pause.json',{'http_status':403})
            with patch.object(controller,'TASK',task),patch.object(controller,'PHASES',[phase]),patch.object(controller,'busy',return_value=False),patch.object(controller,'write_status') as status,patch.object(controller,'launch') as launch:
                controller.supervise();launch.assert_not_called();status.assert_called_once_with('paused_api_access',phase='fixture')


if __name__=='__main__':unittest.main()

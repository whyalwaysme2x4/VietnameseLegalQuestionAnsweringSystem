"""Offline native graph replay probe against a COPY of teammate checkpoints."""
import contextlib
import functools
import json
from pathlib import Path
import sqlite3
import threading
from unittest.mock import patch

from evaluation_tools import test_system_runtime as fixture
from evaluation_tools import retry_deferred_budgets as budget
from evaluation_tools.checkpoint_runtime import atomic_json,file_hash
from evaluation_tools.output_limit_defer import DeferredCases
from evaluation_tools.parallel_runtime import dispatch
from evaluation_tools.system_runtime import SystemStore,partition

ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path('C:/Users/Admin/Downloads/LegalQA_Part2_223_472_Results/versions/02_crossencoder_budget_retry/diagnostics/checkpoints/system_part2.sqlite3')
OUT=ROOT/'runs/finish_remaining30_20261214'


class StopProbe(BaseException):pass


def main():
    from source.generate.generate import Gemini_Generate
    OUT.mkdir(exist_ok=True)
    f=fixture.Tests();f.setUp();store=None;previous=dict(budget.BUDGETS)
    try:
        target=f.folder/'probe.sqlite3'
        with contextlib.closing(sqlite3.connect(SOURCE.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as original:
            with contextlib.closing(sqlite3.connect(target)) as dest:original.backup(dest)
            identity=json.loads(original.execute("select value from meta where key='identity'").fetchone()[0])
            pending={k:json.loads(v) for k,v in original.execute('select sample,receipt from deferred_samples')}
        assert len(pending)==28
        policy=identity['pipeline']['retry_budget_policy']['policy']['max_tokens_map']
        budget.BUDGETS.clear();budget.BUDGETS.update({int(k):v for k,v in policy.items()})
        f.dataset=ROOT/'source_research/Eval_System/eval_system_dataset.csv'
        scope=partition(f.dataset,2);store=SystemStore(target,identity,scope)
        with store.db:
            store.put('deferred_budget_targets',sorted(pending));store.put('deferred_budget_empty_keys',sorted(pending))
        results=[]
        for key,receipt in pending.items():
            module=f.module(2);base=f.build();blocked=[]
            def local(*args,**kwargs):blocked.append('unexpected_local_inference');raise StopProbe()
            original_extract=base.extract_utils.predict
            @functools.wraps(original_extract)
            def extract(*args,**kwargs):return local(*args,**kwargs)
            base.qdrant_utils.search_documents=local;base.extract_utils.predict=extract
            module._build_orchestrator=lambda:base
            gate=fixture.UnpacedGate(f.folder/('gate_'+key[:6]+'.sqlite3'),initial=1,maximum=1,cooldown=0)
            deferred=DeferredCases(f.folder,scope)
            e=budget.BudgetExecution(f.folder,'system',module,identity['pipeline'],store=store,scope=scope,gate=gate,
                                    export_lock=threading.RLock(),deferred=deferred,stop_on_quota=True)
            before=store.db.execute('select id,signature,response,active from calls where sample=? order by id',(key,)).fetchall()
            def post(*args,**kwargs):blocked.append('uncommitted_api_call');raise StopProbe()
            try:
                with patch('httpx.post',post),dispatch(Gemini_Generate,gate):
                    try:e.predict(Gemini_Generate,indices=[int(key.split(':')[0])])
                    except StopProbe:pass
                after=store.db.execute('select id,signature,response,active from calls where sample=? order by id',(key,)).fetchall()
                result={'position':int(key.split(':')[0])+1,'expected_failed_ordinal':receipt['ordinal'],
                        'observed_first_uncommitted_ordinal':e.ordinal-1,'replayed_calls':e.replayed,
                        'blocked':blocked,'prior_calls_unchanged':before==after,
                        'pass':blocked==['uncommitted_api_call'] and e.ordinal-1==receipt['ordinal'] and before==after}
                results.append(result)
            finally:gate.close()
        atomic_json(OUT/'part2_offline_replay_probe.json',{'source_sha256':file_hash(SOURCE),'no_real_network_or_model_inference':True,
                    'all_pass':all(x['pass'] for x in results),'cases':results})
        print('REPLAY_PROBE',sum(x['pass'] for x in results),'/',len(results),flush=True)
    finally:
        budget.BUDGETS.clear();budget.BUDGETS.update(previous)
        if store:store.close()
        f.tearDown()


if __name__=='__main__':main()

"""Replay nineteen copied Union checkpoints offline until first unpaid call."""
import contextlib
import functools
import json
import sqlite3
import threading
from unittest.mock import patch

from evaluation_tools import test_system_runtime as fixture
from evaluation_tools import union_remaining20 as runner
from evaluation_tools.checkpoint_runtime import atomic_json
from evaluation_tools.output_limit_defer import DeferredCases
from evaluation_tools.parallel_runtime import dispatch
from evaluation_tools.system_runtime import SystemStore
from evaluation_tools.retry_deferred_budgets import BudgetExecution,table_fingerprints


class StopProbe(BaseException):pass


def main():
    from source.generate.generate import Gemini_Generate
    f=fixture.Tests();f.setUp();results=[]
    try:
        f.dataset=runner.ROOT/runner.suite.DATA['system']
        for n in runner.POSITIONS:
            if n==52:continue
            source=runner.RUN/'cases'/f'question_{n}'/'checkpoints/system.sqlite3'
            folder=f.folder/f'question_{n}';folder.mkdir()
            target=folder/'copy.sqlite3'
            with contextlib.closing(sqlite3.connect(source.resolve().as_uri()+'?mode=ro',uri=True)) as db:
                meta={k:json.loads(v) for k,v in db.execute('select key,value from meta')}
                with contextlib.closing(sqlite3.connect(target)) as dest:db.backup(dest)
            store=SystemStore(target,meta['identity'],meta['partition'])
            gate=fixture.UnpacedGate(folder/'gate.sqlite3',initial=1,maximum=1,cooldown=0)
            try:
                key=meta['partition']['keys'][0]
                module=f.module();base=f.build();blocked=[]
                def local(*args,**kwargs):blocked.append('unexpected_local_inference');raise StopProbe()
                original_extract=base.extract_utils.predict
                @functools.wraps(original_extract)
                def extract(*args,**kwargs):return local(*args,**kwargs)
                base.qdrant_utils.search_documents=local;base.extract_utils.predict=extract
                module._build_orchestrator=lambda:base
                deferred=DeferredCases(folder,meta['partition'])
                e=BudgetExecution(folder,'system',module,meta['identity']['pipeline'],store=store,scope=meta['partition'],
                    gate=gate,export_lock=threading.RLock(),deferred=deferred,stop_on_quota=True)
                runner.bind_budget(e,runner.FOREIGN_BUDGETS if n in runner.FOREIGN else runner.LOCAL_BUDGETS)
                before=table_fingerprints(store.db)
                expected=store.db.execute('select coalesce(max(ordinal),-1)+1 from calls where active=1').fetchone()[0]
                def post(*args,**kwargs):blocked.append('uncommitted_api_call');raise StopProbe()
                with patch('httpx.post',post),dispatch(Gemini_Generate,gate):
                    try:e.predict(Gemini_Generate,indices=[n-1])
                    except StopProbe:pass
                after=table_fingerprints(store.db)
                # Replay legitimately appends SSE events; paid/local work must not change.
                preserved=all(before[k]==after[k] for k in ['samples','sample_history','calls','steps','errors'])
                ok=blocked==['uncommitted_api_call'] and e.ordinal-1==expected and preserved
                results.append({'position':n,'first_unpaid_ordinal':expected,'observed_ordinal':e.ordinal-1,
                                'blocked':blocked,'cached_work_preserved':preserved,'pass':ok})
            finally:gate.close();store.close()
        atomic_json(runner.RUN/'offline_replay_probe.json',{'all_pass':all(r['pass'] for r in results),
                    'cases':results,'no_real_network_or_model_inference':True})
        print('UNION_REPLAY',sum(r['pass'] for r in results),'/',len(results),flush=True)
        if not all(r['pass'] for r in results):
            print(json.dumps([r for r in results if not r['pass']],indent=2));raise SystemExit(1)
    finally:f.tearDown()


if __name__=='__main__':main()

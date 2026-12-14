"""Durable deferral of truncated-output cases, without accepting partial text."""
import contextlib
import json
from pathlib import Path
import sqlite3
import threading
import time

from evaluation_tools.checkpoint_runtime import atomic_json,digest,file_hash
from evaluation_tools.system_runtime import SystemExecution


def is_output_limit(error):
    from source.generate.openai_compat import ModelResponseError
    return isinstance(error,ModelResponseError) and error.reason=='truncated_output'


class DeferredCases:
    def __init__(self,folder,scope):
        self.folder=Path(folder);self.path=self.folder/'deferred_questions.json';self.lock=threading.RLock()
        self.allowed=set(scope['keys']);self.dataset=scope['dataset_sha256']
        self.data={'schema':1,'dataset_sha256':self.dataset,'items':{},'history':[]}
        if self.path.exists():
            self.data=json.loads(self.path.read_text(encoding='utf-8'))
            assert self.data['dataset_sha256']==self.dataset
            assert set(self.data['items'])<=self.allowed
    def mark(self,key,ordinal,source='runtime'):
        with self.lock:
            assert key in self.allowed
            value={'sample_key':key,'position':int(key.split(':')[0])+1,'ordinal':ordinal,
                   'reason':'truncated_output','source':source,'status':'deferred','updated_epoch':time.time()}
            self.data['items'][key]=value;self.data['history'].append(value.copy());atomic_json(self.path,self.data)
    def keys(self):
        with self.lock:return {k for k,v in self.data['items'].items() if v['status']=='deferred'}
    def positions(self):return sorted(int(k.split(':')[0])+1 for k in self.keys())
    def seed(self,store):
        completed=set(store.records())
        for path in sorted((self.folder/'observations/api_receipts').glob('*.json')):
            r=json.loads(path.read_text(encoding='utf-8'));key=r.get('sample');ordinal=r.get('ordinal')
            if key not in self.allowed or key in completed or key in self.data['items']:continue
            if r.get('http_status')!=200 or r.get('finish_reason')!='length' or type(ordinal) is not int:continue
            # A later successful retry may have already resolved this call.
            with store.lock:
                found=store.db.execute('select 1 from calls where sample=? and ordinal=? and active=1 limit 1',(key,ordinal)).fetchone()
            if not found:self.mark(key,ordinal,'existing_api_receipt')
    def release(self):
        with self.lock:
            for key in list(self.keys()):
                value=self.data['items'][key];value['status']='released_for_retry';value['updated_epoch']=time.time()
                self.data['history'].append(value.copy())
            atomic_json(self.path,self.data)


class DeferringSystemExecution(SystemExecution):
    def __init__(self,*args,deferred,**kwargs):self.deferred=deferred;super().__init__(*args,**kwargs)
    @contextlib.contextmanager
    def observe_quota(self,ordinal):
        try:yield
        except Exception as exc:
            if is_output_limit(exc):
                self.had_error=True;self.deferred.mark(self.current,ordinal)
            else:self.gate.stop('model_call_error')
            raise


def upgrade_identity(path,new_identity,known_runner):
    db=sqlite3.connect(path)
    try:
        old=json.loads(db.execute("select value from meta where key='identity'").fetchone()[0])
        if old==new_identity:return
        if old['pipeline']['run_policy']['runner_sha256']!=file_hash(known_runner):return
        expected=json.loads(json.dumps(old))
        policy=expected['pipeline']['run_policy'];target=new_identity['pipeline']['run_policy']
        assert 'defer_truncated_output' not in policy and 'defer_helper_sha256' not in policy
        policy.update(runner_sha256=target['runner_sha256'],defer_truncated_output=True,defer_helper_sha256=target['defer_helper_sha256'])
        assert expected==new_identity,'Unrelated source/model/data/profile change during deferral upgrade'
        receipt={'reason':'User authorized postponing output-limit cases, retry later; budgets/pipeline unchanged',
                 'old_identity_hash':digest(old),'new_identity_hash':digest(new_identity),
                 'completed_preserved':db.execute('select count(*) from samples where completed=1').fetchone()[0],
                 'successful_calls_preserved':db.execute('select count(*) from calls where active=1').fetchone()[0],
                 'created_epoch':time.time()}
        with db:
            for k,v in [('identity',new_identity),('identity_hash',digest(new_identity)),('output_limit_deferral_upgrade',receipt)]:
                db.execute('insert or replace into meta(key,value) values (?,?)',(k,json.dumps(v,ensure_ascii=False,sort_keys=True)))
        atomic_json(Path(path).parent/'output_limit_deferral_upgrade.json',receipt)
    finally:db.close()

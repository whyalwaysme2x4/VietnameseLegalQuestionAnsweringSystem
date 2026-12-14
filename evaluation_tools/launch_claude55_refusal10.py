"""Background subprocess supervisor: record exit, never restart automatically."""
from pathlib import Path
from datetime import datetime,timezone
import json
import os
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/claude_sonnet55_refusal10_20261213'


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    started=datetime.now(timezone.utc).isoformat()
    with (RUN/'runner.stdout.log').open('a',encoding='utf-8') as out,(RUN/'runner.stderr.log').open('a',encoding='utf-8') as err:
        proc=subprocess.Popen([sys.executable,'-X','utf8','-X','faulthandler','-u',
            str(ROOT/'evaluation_tools/claude55_refusal10.py')],cwd=ROOT,stdout=out,stderr=err,
            env=os.environ.copy(),creationflags=subprocess.CREATE_NO_WINDOW)
        (RUN/'launcher.json').write_text(json.dumps({'pid':proc.pid,'supervisor_pid':os.getpid(),
            'started_utc':started,'model':'claude-sonnet-5-5','reasoning':'default','reranker':False,
            'positions':[10,11,13,26,35,37,41,42,43,44],'count':10,'fresh_outputs':True,'initial_api_inflight':1,'maximum_workers':1,
            'generator_only_structured_outputs':True,
            'connection_retries':5,'retry_delays_seconds':[5,10,20,40,60],
            'automatic_run_outside_selection':False,'automatic_restart':False},indent=2),encoding='utf-8')
        code=proc.wait()
        (RUN/'process_exit.json').write_text(json.dumps({'pid':proc.pid,'returncode':code,
            'unsigned_hex':hex(code & 0xffffffff),'ended_utc':datetime.now(timezone.utc).isoformat()},indent=2),encoding='utf-8')
        if code:
            path=RUN/'status.json'
            value=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
            if value.get('state') not in ('interrupted','paused_or_incomplete','completed'):
                value.update(state='unexpected_process_exit',returncode=code,exit_hex=hex(code & 0xffffffff))
                temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value),encoding='utf-8');temporary.replace(path)


if __name__=='__main__':main()

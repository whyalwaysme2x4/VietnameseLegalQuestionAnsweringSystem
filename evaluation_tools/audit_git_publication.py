"""Inventory publishable source and detect secrets without printing values."""
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'codex_handoff/git_publication_20261215'
PATTERNS={
 'api_token':re.compile(r'\b(?:sk-[A-Za-z0-9_-]{18,}|hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AIza[A-Za-z0-9_-]{30,}|(?:AKIA|ASIA)[A-Z0-9]{16})\b'),
 'private_key':re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
}


def main():
    tracked=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
    candidates=set(filter(None,tracked))
    candidates.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'evaluation_tools').glob('*.py'))
    candidates.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'evaluation_tools').glob('*.ps1'))
    candidates.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'source').rglob('*.py'))
    candidates.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'source_research/Eval_System/dataset_revisions').rglob('*') if p.is_file())
    excluded=[]; files=[]; findings=[]
    for name in sorted(candidates):
        p=ROOT/name
        if not p.is_file():continue
        reason=None
        if name.startswith(('dataset/qdrant_data/','rerank_model/')):reason='local storage/training artifacts outside source snapshot'
        elif p.suffix.lower() in ('.db','.sqlite','.sqlite3','.pt','.pth','.bin','.safetensors','.bak'):reason='local database/model artifact'
        elif '__pycache__' in p.parts:reason='cache'
        if reason:
            excluded.append({'path':name,'reason':reason,'bytes':p.stat().st_size});continue
        data=p.read_bytes()
        files.append({'path':name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
        try:text=data.decode('utf-8')
        except UnicodeDecodeError:continue
        for rule,pattern in PATTERNS.items():
            for m in pattern.finditer(text):
                findings.append({'path':name,'line':text.count('\n',0,m.start())+1,'rule':rule})
    OUT.mkdir(exist_ok=True)
    result={'files':files,'excluded':excluded,'secret_candidates':findings}
    (OUT/'inventory.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({'publish_files':len(files),'publish_bytes':sum(f['bytes'] for f in files),
                      'largest':sorted(files,key=lambda f:f['bytes'],reverse=True)[:12],
                      'excluded_files':len(excluded),'secret_candidates':findings},ensure_ascii=False,indent=2))


if __name__=='__main__':main()

"""Copy a source-only snapshot into a dedicated destination-history worktree.

This never rewrites or stages the active application checkout, its notebooks,
databases, models, caches, reports or checkpoints.
"""
import ast
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[1]
DEST=Path('C:/Users/Admin/.codex/worktrees/source-publication-20261215/VietnameseLegalQuestionAnsweringSystem')
RECEIPT=ROOT/'codex_handoff/git_publication_20261215'
TOKEN=re.compile(r'\b(?:sk-[A-Za-z0-9_-]{18,}|hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AIza[A-Za-z0-9_-]{30,}|(?:AKIA|ASIA)[A-Z0-9]{16})\b')


def main():
    assert DEST.resolve().is_relative_to(Path('C:/Users/Admin/.codex/worktrees').resolve())
    assert subprocess.check_output(['git','branch','--show-current'],cwd=DEST,text=True).strip()=='codex/source-publication-20261215'
    data=json.loads((RECEIPT/'inventory.json').read_text(encoding='utf8'))
    redactions=[];copied=[]
    for entry in data['files']:
        name=entry['path']
        src=ROOT/name;target=DEST/name
        assert target.resolve().is_relative_to(DEST.resolve())
        content=src.read_bytes()
        assert hashlib.sha256(content).hexdigest()==entry['sha256'],name
        if src.suffix=='.ipynb':
            notebook=json.loads(content)
            count=0
            for cell in notebook.get('cells',[]):
                text=''.join(cell.get('source',[]))
                if TOKEN.search(text):
                    if cell.get('cell_type')=='code':
                        pattern=re.compile(r'''(["'])(?:sk-[A-Za-z0-9_-]{18,}|hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AIza[A-Za-z0-9_-]{30,})\1''')
                        text,n=pattern.subn('os.environ["HF_TOKEN"]',text)
                        count+=n
                        if n and not re.search(r'^import os\b',text,re.M):text='import os\n'+text
                    text,n=TOKEN.subn('REDACTED_TOKEN',text);count+=n
                    cell['source']=text.splitlines(keepends=True)
            serialized=json.dumps(notebook,ensure_ascii=False,indent=1)+'\n'
            serialized,n=TOKEN.subn('REDACTED_TOKEN',serialized);count+=n
            if count:
                content=serialized.encode('utf8')
                redactions.append({'path':name,'token_occurrences_removed':count})
        assert not TOKEN.search(content.decode('utf8',errors='ignore')),name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(content)
        copied.append({'path':name,'source_sha256':entry['sha256'],'published_sha256':hashlib.sha256(content).hexdigest()})
    # Never include a secret-bearing runtime .env; reflect only non-secret endpoint selectors.
    selectors={}
    for line in (ROOT/'.env').read_text(encoding='utf8').splitlines():
        match=re.match(r'^\s*(LLM_PROVIDER|OPENAI_BASE_URL|OPENAI_MODEL|TORCH_DEVICE)\s*=\s*(.*)$',line)
        if match:
            value=match[2].strip().strip('"\'')
            assert not TOKEN.search(value)
            selectors[match[1]]=value
    envpath=DEST/'.env.example'
    example=envpath.read_text(encoding='utf8')
    for name,value in selectors.items():
        example=re.sub(r'^'+name+r'=.*$',lambda m:name+'='+json.dumps(value),example,flags=re.M)
    example=example.replace('# --- Nghimmo GPT API (set the key locally in .env; never commit it) ---',
                            '# --- OpenAI-compatible API (set the key locally in .env; never commit it) ---')
    if not re.search(r'^HF_TOKEN=',example,re.M):example+='\n# Required when downloading private Hugging Face repositories.\nHF_TOKEN=\n'
    envpath.write_text(example,encoding='utf8')
    ignore='''# Credentials and local configuration
.env
.env.*
!.env.example
*.pem
*.key

# Python environments and caches
.venv/
venv/
__pycache__/
*.py[cod]
.pytest_cache/
.mypy_cache/
.tmp_uv_cache/
.ipynb_checkpoints/

# Local databases, conversations, model artifacts and vector storage
*.db
*.db-*
*.sqlite
*.sqlite-*
*.sqlite3
*.sqlite3-*
*.bak
*.safetensors
*.pt
*.pth
dataset/qdrant_data/
rerank_model/

# Local experiment outputs and private handoff material
runs/
checkpoints/
tmp/
codex_handoff/
AGENTS.md
INTERVIEW_PREPARATION_DOSSIER.md
.tmp_*
*.log
*.zip
.DS_Store
Thumbs.db
'''
    (DEST/'.gitignore').write_text(ignore,encoding='utf8')
    readme=DEST/'README.md'
    text=readme.read_text(encoding='utf8')
    text=text.replace('Reasoning and generation are powered by **AWS Bedrock (Claude Sonnet 4.5)** with a configurable Gemini fallback.',
                      'Reasoning and generation use a configurable **OpenAI-compatible API**. The example configuration selects **Claude Sonnet 5.5**; Bedrock and Gemini are also selectable through `LLM_PROVIDER`.')
    text=text.replace('**Generate** — Claude Sonnet 4.5 answers','**Generate** — the configured LLM answers')
    text=text.replace('| LLM              | AWS Bedrock — Claude Sonnet 4.5                      |',
                      '| LLM              | Configurable OpenAI-compatible API / Bedrock / Gemini |')
    text+='\n\n## Published source snapshot\n\nSee [SOURCE_SNAPSHOT.md](SOURCE_SNAPSHOT.md) for configuration, model access, excluded local state, and the distinction between the native web pipeline and experiment variants.\n'
    readme.write_text(text,encoding='utf8')
    (DEST/'SOURCE_SNAPSHOT.md').write_text('''# Source snapshot

This repository contains the current application source, frontend, corpus files,
research notebooks, evaluation code and checkpoint-capable evaluation runners.
It is based on Bùi Văn Huy's
[Vietnamese Legal QA project](https://github.com/bhuy71/Vietnamese-Legal-QA-System-using-Agentic-RAG-and-Fine-Tuned-Language-Models).
Original author credit and existing experimental artifacts retain their attribution.
Historical outputs in source_research are not new measurements of this snapshot.

## Configuration and startup

1. Create a Python environment and install requirements.txt. Select a PyTorch
   build compatible with the operating system and GPU, as appropriate.
2. Copy .env.example to .env and fill the API key locally. The OpenAI-compatible
   route uses OPENAI_BASE_URL, OPENAI_MODEL and OPENAI_API_KEY.
3. The three minhquang24 Hugging Face repositories are private mirrors. An
   authorized HF_TOKEN is required to download them; model weights are not
   embedded in this Git repository.
4. Start Qdrant and populate the Domain_Law collection before issuing corpus
   questions. A new docker-compose volume starts empty. The corpus JSON and
   original indexing notebooks are included, but the laptop's live Qdrant volume
   and external model cache are not. Indexing must use the matching embedding,
   dimension, distance and metadata format; do not treat a fresh empty collection
   as the evaluated historical index.
5. Start the native app with uvicorn main:app --host 127.0.0.1 --port 8080.
   SQLite conversation tables are created on initialization.

## Runtime and experiment variants

The native web pipeline performs multi-query retrieval, RRF, CrossEncoder
top-5, BERT extraction, grading, generation and grounding checks. Model prompts
and pipeline logic were copied from the active checkout. The API wrapper
supports compatible providers and bounded empty-content retries.

evaluation_tools includes checkpoint and rate-limit helpers, native runners,
historical provider experiments, and Union selection experiments. These are
different experimental configurations, not a single interchangeable benchmark.
Several historical scripts refer to local runs and handoff manifests that are
not published; select and review a runner's inputs before executing it. Do not
run historical launch scripts indiscriminately. Benchmark calls consume API
quota; no benchmark or training is run by cloning this repository.

## Excluded local state

API keys, .env, authentication tokens, conversation databases, user facts, local
run/checkpoint databases, logs, virtual environments, model/training artifacts,
live Qdrant storage and private handoff material are excluded. Two old notebook
token literals were replaced with HF_TOKEN environment lookups in the published
copy; the original local notebooks are preserved. The published commit is based
on this destination repository's initial commit so secret-bearing upstream Git
history is not imported.

Reports generated locally remain separate from this source-code publication.
''',encoding='utf8')
    findings=[];python_files=0;notebooks=0
    for path in DEST.rglob('*'):
        if not path.is_file() or path.name=='.git':continue
        name=path.relative_to(DEST).as_posix()
        content=path.read_bytes()
        if TOKEN.search(content.decode('utf8',errors='ignore')):findings.append(name)
        assert path.stat().st_size < 100*1024*1024,name
        if path.suffix=='.py':ast.parse(content.decode('utf-8-sig'),filename=name);python_files+=1
        if path.suffix=='.ipynb':json.loads(content);notebooks+=1
    assert not findings,findings
    result={'destination':str(DEST),'copied_files':len(copied),'notebook_token_redactions':redactions,
            'python_files_syntax_checked':python_files,'notebooks_json_checked':notebooks,
            'secret_candidates_remaining':findings,'files':copied,'local_sources_modified':False}
    (RECEIPT/'prepared.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='files'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()

"""Offline model transfer + local Qdrant snapshot. Never calls a GPT API.

export: stage exact runtime assets without credentials or evaluation caches.
install: copy pinned caches on the teammate's machine; optional safe restore.
zip: make an allowlisted source/runtime ZIP, excluding .env/private run state.
"""
import argparse
import contextlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation_tools.checkpoint_runtime import atomic_bytes,atomic_json,file_hash

BASE=ROOT/'runs/gpt6sol_20261211'
ASSETS=BASE/'teammate_runtime'
CONTAINER='legalqa_original_gpt6sol_git_20261211'
IMAGE='qdrant/qdrant:v1.14.1'
COLLECTION='Domain_Law'
CACHE_NAMES={'HF_HUB_CACHE':'hf_hub','HF_MODULES_CACHE':'hf_modules'}


def cache_root():
    return Path.home()/'.cache/legalqa-original-gpt-eval'


def safe_member(root,relative):
    path=Path(relative)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Unsafe runtime asset path')
    target=(Path(root)/path).resolve()
    if not target.is_relative_to(Path(root).resolve()):
        raise ValueError('Runtime asset outside its intended folder')
    return target


def copy_verified(source,target,expected):
    if file_hash(source)!=expected:
        raise ValueError('Source runtime hash mismatch: '+source.name)
    if target.exists():
        if file_hash(target)!=expected:
            raise ValueError('Existing target differs; refusing to overwrite: '+str(target))
        return
    target.parent.mkdir(parents=True,exist_ok=True)
    partial=target.with_name(target.name+'.transfer_partial')
    shutil.copyfile(source,partial)
    if file_hash(partial)!=expected:
        raise ValueError('Transferred runtime bytes do not match')
    partial.replace(target)


def environment_example(settings):
    # Config.py uses legacy env names; do not serialize Settings/credentials.
    mapping={'LLM_PROVIDER':'LLM_PROVIDER','OPENAI_BASE_URL':'OPENAI_BASE_URL','OPENAI_MODEL':'OPENAI_MODEL',
             'URL_QDRANT_LOCAL':'URL_QDRANT_LOCAL','EXIST_COLLECTION_NAME':'EXIST_COLLECTION_NAME',
             'MODEL_EMBEDDING':'MODEL_EMBEDDING','GENERATE_MODEL_EXTRACT':'MODEL_EXTRACT',
             'GENERATE_MODEL_TOKENIZER':'TOKENIZER','MODEL_RERANK':'RERANK','PATH_PROMPT':'YAML_PATH',
             'PATH_INFOR':'PATH_INFOR','MAX_ITERATIONS':'MAX_ITERATIONS','GRADER_THRESHOLD':'GRADER_THRESHOLD',
             'HALLUCINATION_CHECK_ENABLED':'HALLUCINATION_CHECK_ENABLED'}
    lines=['# Public benchmark configuration; fill your own API key.']
    for variable,field in mapping.items():
        value=settings[field]
        if isinstance(value,bool): value=str(value).lower()
        lines.append(variable+'='+str(value))
    lines.extend(['TORCH_DEVICE='+settings['DEVICE']['device'],'OPENAI_API_KEY=','TAVILY_API_KEY='])
    return '\n'.join(lines)+'\n'


def export_assets():
    ASSETS.mkdir(parents=True,exist_ok=True)
    with contextlib.closing(sqlite3.connect((BASE/'checkpoints/system_part1.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)) as db:
        identity=json.loads(db.execute("SELECT value FROM meta WHERE key='identity'").fetchone()[0])['pipeline']
    transferred={}
    for key,expected in identity['model_files'].items():
        prefix,relative=key.split('/',1)
        alias=CACHE_NAMES[prefix]
        source=safe_member(cache_root()/alias,relative)
        member='model_cache/'+alias+'/'+relative
        copy_verified(source,safe_member(ASSETS,member),expected)
        transferred[member]=expected
    snapshot=ASSETS/'Domain_Law.snapshot'
    if not snapshot.exists():
        from qdrant_client import QdrantClient
        with contextlib.closing(QdrantClient(url='http://127.0.0.1:6333',check_compatibility=False,timeout=300)) as client:
            info=client.get_collection(COLLECTION)
            vector=info.config.params.vectors['']
            if info.points_count!=11477 or vector.size!=768 or vector.distance.value!='Cosine':
                raise ValueError('Unexpected original index point count')
            description=client.create_snapshot(COLLECTION,wait=True)
            name=urllib.parse.quote(description.name,safe='')
            url=f'http://127.0.0.1:6333/collections/{COLLECTION}/snapshots/{name}'
            partial=snapshot.with_suffix('.snapshot.transfer_partial')
            with urllib.request.urlopen(url,timeout=300) as response,partial.open('wb') as target:
                shutil.copyfileobj(response,target,length=1024*1024)
            partial.replace(snapshot)
            if client.get_collection(COLLECTION).points_count!=11477:
                raise ValueError('Collection changed while exporting')
    transferred['Domain_Law.snapshot']=file_hash(snapshot)
    packages={dist.metadata['Name']:dist.version for dist in importlib.metadata.distributions()
              if dist.metadata['Name'] and dist.metadata['Name'].lower() not in ('pip','setuptools','wheel')}
    atomic_bytes(ASSETS/'requirements.lock.txt',('\n'.join(name+'=='+version for name,version in sorted(packages.items(),key=lambda x:x[0].lower()))+'\n').encode('utf-8'))
    atomic_bytes(ASSETS/'public_runtime.env.example',environment_example(identity['settings']).encode('utf-8'))
    atomic_json(ASSETS/'runtime_manifest.json',{'schema':1,'files':transferred,'pipeline_identity':identity,
        'qdrant_image':IMAGE,'collection':COLLECTION,'points':11477,'dimension':768,'distance':'Cosine',
        'note':'No API key, conversation DB, benchmark checkpoint or stop marker included.'})
    print(json.dumps({'runtime_assets':str(ASSETS),'model_files':len(identity['model_files']),
                      'snapshot_sha256':transferred['Domain_Law.snapshot'],'gpt_api_calls':0}))


def restore_index(manifest):
    expected=manifest['files']['Domain_Law.snapshot']
    inspect=subprocess.run(['docker','inspect','--format','{{json .Config.Labels}}',CONTAINER],capture_output=True,text=True)
    if inspect.returncode==0:
        labels=json.loads(inspect.stdout) or {}
        if labels.get('legalqa.snapshot_sha256')!=expected:
            raise ValueError('Container name already exists without matching transfer label; refusing to modify it')
    else:
        subprocess.run(['docker','run','-d','--name',CONTAINER,'--label','legalqa.snapshot_sha256='+expected,
            '-p','127.0.0.1:6333:6333','-p','127.0.0.1:6334:6334',
            '--mount','type=volume,src='+CONTAINER+',dst=/qdrant/storage',IMAGE],check=True)
    from qdrant_client import QdrantClient,models
    with contextlib.closing(QdrantClient(url='http://127.0.0.1:6333',check_compatibility=False,timeout=300)) as client:
        for attempt in range(30):
            try:
                client.get_collections()
                break
            except Exception:
                if attempt==29: raise
                time.sleep(1)
        if not client.collection_exists(COLLECTION):
            subprocess.run(['docker','exec',CONTAINER,'mkdir','-p','/qdrant/snapshots/Domain_Law'],check=True)
            subprocess.run(['docker','cp',str(ASSETS/'Domain_Law.snapshot'),CONTAINER+':/qdrant/snapshots/Domain_Law/transfer.snapshot'],check=True)
            checksum=subprocess.check_output(['docker','exec',CONTAINER,'sha256sum','/qdrant/snapshots/Domain_Law/transfer.snapshot'],text=True).split()[0]
            if checksum!=expected: raise ValueError('Snapshot transfer checksum differs')
            client.recover_snapshot(COLLECTION,'file:///qdrant/snapshots/Domain_Law/transfer.snapshot',
                                    priority=models.SnapshotPriority.SNAPSHOT,wait=True)
        info=client.get_collection(COLLECTION)
        vector=info.config.params.vectors['']
        if info.points_count!=11477 or vector.size!=768 or str(vector.distance.value)!='Cosine':
            raise ValueError('Restored index does not match original count/dimension/distance')


def install_assets(restore=False):
    manifest=json.loads((ASSETS/'runtime_manifest.json').read_text(encoding='utf-8'))
    for member,expected in manifest['files'].items():
        source=safe_member(ASSETS,member)
        if file_hash(source)!=expected: raise ValueError('Asset hash mismatch: '+member)
        if member.startswith('model_cache/'):
            copy_verified(source,safe_member(cache_root(),member.removeprefix('model_cache/')),expected)
    expected_cache={member.removeprefix('model_cache/') for member in manifest['files'] if member.startswith('model_cache/')}
    actual_cache={p.relative_to(cache_root()).as_posix() for p in cache_root().rglob('*')
                  if p.is_file() and '__pycache__' not in p.parts and '.locks' not in p.parts}
    if actual_cache!=expected_cache:
        raise ValueError('Dedicated model cache has extra files; review it before running, do not silently mix model lineages')
    if restore: restore_index(manifest)
    print('Runtime cache verified and copied. No GPT API calls. Configure your own .env before running part 2.')


def create_zip(output):
    manifest=json.loads((ASSETS/'runtime_manifest.json').read_text(encoding='utf-8'))
    tracked=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode('utf-8').split('\0')
    selected=set()
    for name in tracked:
        if not name: continue
        path=Path(name)
        if path.name.startswith('.env') or any(part in ('.git','.venv','__pycache__') for part in path.parts): continue
        if path.suffix.lower() in ('.db','.sqlite3','.bak','.log') and path.parts[0]!='dataset': continue
        selected.add(name)
    selected.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'evaluation_tools').glob('*.py'))
    selected.update('runs/gpt6sol_20261211/'+name for name in (
        'run_system_evals.py','run_original_evals.py','run_parallel_evals.py','git_index_manifest.json','system_partition_plan.json'))
    selected.update(safe_member(ASSETS,name).relative_to(ROOT).as_posix() for name in manifest['files'])
    selected.update((ASSETS/name).relative_to(ROOT).as_posix() for name in ('requirements.lock.txt','runtime_manifest.json'))
    selected.update('codex_handoff/'+name for name in ('SYSTEM_RUNNER.md','TEAMMATE_250.md','TEAMMATE_CODEX_PROMPT.md'))
    for member,expected in manifest['files'].items():
        if file_hash(safe_member(ASSETS,member))!=expected: raise ValueError('Cannot zip an altered runtime asset')
    output=Path(output).resolve()
    if output.exists(): raise ValueError('Refusing to overwrite an existing ZIP')
    output.parent.mkdir(parents=True,exist_ok=True)
    fd,temporary=tempfile.mkstemp(prefix='.'+output.name+'.',suffix='.partial',dir=output.parent)
    os.close(fd)
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as archive:
        for name in sorted(selected):
            path=safe_member(ROOT,name)
            if not path.is_file(): raise ValueError('Missing required handoff file: '+name)
            archive.write(path,name)
        # Always generate the example from public whitelist, never copy .env.
        archive.writestr('.env.example',environment_example(manifest['pipeline_identity']['settings']))
        archive.writestr((ASSETS/'public_runtime.env.example').relative_to(ROOT).as_posix(),
                         environment_example(manifest['pipeline_identity']['settings']))
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise ValueError('ZIP CRC verification failed; final archive not published')
    Path(temporary).replace(output)
    checksum=file_hash(output)
    atomic_bytes(output.with_name(output.name+'.sha256.txt'),(checksum+'  '+output.name+'\n').encode('utf-8'))
    print(json.dumps({'zip':str(output),'files':len(selected)+2,'bytes':output.stat().st_size,
                      'sha256':checksum,'zip_crc':'ok','gpt_api_calls':0}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('export','install','zip'))
    parser.add_argument('--restore-index',action='store_true')
    parser.add_argument('--output',type=Path,default=BASE/'LegalQA_System_Part2_250.zip')
    args=parser.parse_args()
    if args.action=='export': export_assets()
    elif args.action=='install': install_assets(args.restore_index)
    else: create_zip(args.output)

"""Prepare/upload exact inference checkpoints; never import or retrain models.

Usage: python evaluation_tools/mirror_private_hf_models.py prepare|upload|activate
Credentials: HF_TOKEN in gitignored .env, process env, or existing HF login.
Upload does not change application configuration or historical artifacts.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

from dotenv import dotenv_values
from huggingface_hub import HfApi, get_token, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'runs' / 'hf_private_minhquang24'
CACHE = Path.home() / '.cache/legalqa-original-gpt-eval/hf_hub'
MODELS = ['embedding_finetuned', 'bert_extract_full_fine-tuned', 'rerank_model']


def digest(path, git=False):
    h = hashlib.sha1() if git else hashlib.sha256()
    if git:
        h.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def verify_files(folder, expected):
    for name, data in expected.items():
        p = folder / name
        if not p.is_file() or digest(p) != data['sha256']:
            raise RuntimeError(f'Local file changed: {name}')


def prepare(source_namespace=None):
    if not source_namespace:
        previous = json.loads((DEST / 'manifest.json').read_text(encoding='utf-8'))
        owners = {e['source_repo'].split('/')[0] for e in previous['models']}
        if len(owners) != 1:
            raise RuntimeError('Specify --source-namespace to identify the upstream checkpoints')
        source_namespace = owners.pop()
    api = HfApi(token=False)
    manifest = {'namespace': 'minhquang24', 'private': True,
                'scope': 'Exact inference checkpoint mirror, not a new training run',
                'models': []}
    for name in MODELS:
        source = f'{source_namespace}/{name}'
        cache = CACHE / ('models--' + source.replace('/', '--'))
        revision = (cache / 'refs/main').read_text().strip()
        snapshot = cache / 'snapshots' / revision
        info = api.model_info(source, revision=revision, files_metadata=True)
        remote = {s.rfilename: s for s in info.siblings}
        folder = DEST / 'models' / name
        folder.mkdir(parents=True, exist_ok=True)
        files = {}
        for p in sorted(snapshot.rglob('*')):
            if not p.is_file():
                continue
            rel = p.relative_to(snapshot).as_posix()
            if rel not in remote:
                raise RuntimeError(f'Unexpected cache file: {source}/{rel}')
            sha = digest(p)
            r = remote[rel]
            if r.size != p.stat().st_size:
                raise RuntimeError(f'Source size mismatch: {source}/{rel}')
            if r.lfs:
                expected = r.lfs.sha256 if hasattr(r.lfs, 'sha256') else r.lfs['sha256']
                if sha != expected:
                    raise RuntimeError(f'Source LFS hash mismatch: {source}/{rel}')
            elif digest(p, git=True) != r.blob_id:
                raise RuntimeError(f'Source Git blob mismatch: {source}/{rel}')
            dest = folder / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                if digest(dest) != sha:
                    raise RuntimeError(f'Staged file changed; preserving it: {dest.name}')
            else:
                try:
                    os.link(p.resolve(), dest)
                except OSError:
                    shutil.copy2(p, dest)
            files[rel] = {'sha256': sha, 'bytes': p.stat().st_size}
        if 'model.safetensors' not in files or 'config.json' not in files:
            raise RuntimeError(f'Incomplete inference checkpoint: {source}')
        entry = {'source_repo': source, 'source_revision': revision,
                 'target_repo': f'minhquang24/{name}', 'files': files,
                 'source_files_not_in_runtime_snapshot': sorted(set(remote) - set(files)),
                 'weights_tokenizer_config_unchanged': True}
        provenance = folder / 'MIRROR_PROVENANCE.json'
        save(provenance, entry)
        # Preserve the original model card when one exists. Add attribution
        # only for repos whose runtime snapshot has no model card.
        card = folder / 'README.md'
        if 'README.md' not in files and not card.exists():
            card.write_text(
                f'# Private inference mirror\n\nSource: https://huggingface.co/{source}\n\n'
                f'Source revision: `{revision}`.\n\n'
                f'Original checkpoint by {source_namespace}; mirrored without retraining or modifying '
                'weights, tokenizer, or configuration. This mirror does not claim new authorship.\n\n'
                'Training optimizer/RNG states are not required for inference and are not included. '
                'Original external custom-code dependencies remain unchanged.\n', encoding='utf-8')
        entry['upload_files'] = {p.relative_to(folder).as_posix():
                                 {'sha256': digest(p), 'bytes': p.stat().st_size}
                                 for p in folder.rglob('*') if p.is_file()}
        manifest['models'].append(entry)
        print(f'Prepared {entry["target_repo"]}: {len(files)} original files, verified hashes', flush=True)
    save(DEST / 'manifest.json', manifest)
    print('Prepared only. No upload, configuration change, or model inference.')


def upload():
    manifest = json.loads((DEST / 'manifest.json').read_text(encoding='utf-8'))
    token = os.getenv('HF_TOKEN') or dotenv_values(ROOT / '.env').get('HF_TOKEN') or get_token()
    if not token:
        raise RuntimeError('HF_AUTH_REQUIRED: configure HF_TOKEN privately or log in to Hugging Face')
    api = HfApi(token=token)
    if api.whoami().get('name') != 'minhquang24':
        raise RuntimeError('Authenticated account must be minhquang24; no repository was modified')
    for entry in manifest['models']:
        folder = DEST / 'models' / entry['target_repo'].split('/')[1]
        verify_files(folder, entry['upload_files'])
        target = entry['target_repo']
        if api.repo_exists(target, repo_type='model'):
            info = api.model_info(target)
            if not info.private:
                raise RuntimeError(f'Existing repo is public; refusing to upload: {target}')
            existing = set(api.list_repo_files(target)) - {'.gitattributes'}
            if existing - set(entry['upload_files']):
                raise RuntimeError(f'Existing repo has unrelated files; preserving them: {target}')
        else:
            api.create_repo(target, repo_type='model', private=True)
        print(f'Uploading {target} (private)', flush=True)
        api.upload_folder(repo_id=target, repo_type='model', folder_path=folder,
                          allow_patterns=list(entry['upload_files']),
                          commit_message=f'Mirror original inference checkpoint from {entry["source_repo"]}')
        info = api.model_info(target, files_metadata=True)
        if not info.private:
            raise RuntimeError(f'Privacy verification failed: {target}')
        remote = {s.rfilename: s for s in info.siblings}
        for name, expected in entry['upload_files'].items():
            r = remote.get(name)
            p = folder / name
            if r is None or r.size != expected['bytes']:
                raise RuntimeError(f'Upload size verification failed: {target}/{name}')
            remote_hash = ((r.lfs.sha256 if hasattr(r.lfs, 'sha256') else r.lfs['sha256'])
                           if r.lfs else r.blob_id)
            local_hash = expected['sha256'] if r.lfs else digest(p, git=True)
            if remote_hash != local_hash:
                raise RuntimeError(f'Upload hash verification failed: {target}/{name}')
        entry['uploaded_revision'] = info.sha
        save(DEST / 'upload_receipt.json', manifest)
        print(f'Verified private repo {target}, revision {info.sha}', flush=True)
    print('All uploads verified. Application configuration has NOT been changed.')


def activate():
    receipt = json.loads((DEST / 'upload_receipt.json').read_text(encoding='utf-8'))
    entries = receipt['models']
    if len(entries) != 3 or any(not e.get('uploaded_revision') for e in entries):
        raise RuntimeError('All three private uploads must be verified before activation')
    token = os.getenv('HF_TOKEN') or dotenv_values(ROOT / '.env').get('HF_TOKEN') or get_token()
    if not token:
        raise RuntimeError('HF authentication required before activation')
    api = HfApi(token=token)
    if api.whoami().get('name') != 'minhquang24':
        raise RuntimeError('Authenticated account must be minhquang24')
    for entry in entries:
        info = api.model_info(entry['target_repo'])
        if not info.private or info.sha != entry['uploaded_revision']:
            raise RuntimeError('Remote repository privacy or revision changed')
        stage = DEST / 'models' / entry['target_repo'].split('/')[1]
        verify_files(stage, entry['upload_files'])
        cache = CACHE / ('models--' + entry['target_repo'].replace('/', '--'))
        snapshot = cache / 'snapshots' / entry['uploaded_revision']
        for name, expected in entry['upload_files'].items():
            dest = snapshot / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                if digest(dest) != expected['sha256']:
                    raise RuntimeError('Existing destination cache differs; preserving it')
            else:
                try:
                    os.link(stage / name, dest)
                except OSError:
                    shutil.copy2(stage / name, dest)
        (cache / 'refs').mkdir(parents=True, exist_ok=True)
        (cache / 'refs/main').write_text(entry['uploaded_revision'], encoding='utf-8')
        for name in entry['files']:
            hf_hub_download(repo_id=entry['target_repo'], filename=name,
                            cache_dir=CACHE, local_files_only=True, token=token)
    by_name = {e['target_repo'].split('/')[1]: e for e in entries}
    mapping = {
        key: (by_name[name]['source_repo'], by_name[name]['target_repo'])
        for key, name in {
            'MODEL_EMBEDDING': 'embedding_finetuned',
            'GENERATE_MODEL_EXTRACT': 'bert_extract_full_fine-tuned',
            'GENERATE_MODEL_TOKENIZER': 'bert_extract_full_fine-tuned',
            'MODEL_RERANK': 'rerank_model',
        }.items()
    }
    updates = []
    # Validate both files completely before mutating either. Preserve all
    # other bytes, including unrelated existing credentials and comments.
    for config_name in ('.env', '.env.example'):
        path = ROOT / config_name
        raw = path.read_bytes()
        text = raw.decode('utf-8')
        values = dotenv_values(path)
        for key, (old, new) in mapping.items():
            if values.get(key) not in (old, new):
                raise RuntimeError(f'Unexpected existing model configuration: {config_name}/{key}')
            pattern = re.compile(r'^(\s*(?:export\s+)?' + re.escape(key) + r'\s*=)([^\r\n]*)', re.M)
            matches = list(pattern.finditer(text))
            if len(matches) != 1:
                raise RuntimeError(f'Ambiguous configuration: {config_name}/{key}')
            text = pattern.sub(lambda m: m.group(1) + m.group(2).replace(old, new), text)
        updates.append((path, raw, text.encode('utf-8')))
    for path, original, replacement in updates:
        if path.read_bytes() != original:
            raise RuntimeError('Configuration changed concurrently; activation stopped')
        if replacement != original:
            path.write_bytes(replacement)
    save(DEST / 'activation_receipt.json', {
        'model_ids': {k: v[1] for k, v in mapping.items()},
        'verified_private_revisions': {e['target_repo']: e['uploaded_revision'] for e in entries},
        'offline_cache_ready': True, 'weights_tokenizer_config_unchanged': True,
        'historical_benchmark_artifacts_modified': False,
        'application_restart_required': True,
    })
    print('Private namespace activated in .env/.env.example; exact offline cache ready. Restart required.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'upload', 'activate'])
    parser.add_argument('--source-namespace', help='Upstream namespace; existing manifest is reused by default')
    args = parser.parse_args()
    try:
        if args.action == 'prepare':
            prepare(args.source_namespace)
        else:
            {'upload': upload, 'activate': activate}[args.action]()
    except Exception as error:
        # Do not serialize arbitrary authenticated HTTP exceptions or tokens.
        if isinstance(error, RuntimeError):
            print(str(error), file=__import__('sys').stderr)
        else:
            print(f'Operation failed: {type(error).__name__}. No credentials printed.', file=__import__('sys').stderr)
        raise SystemExit(1)

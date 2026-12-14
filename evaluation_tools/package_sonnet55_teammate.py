"""Create a verified, credential-free Sonnet source/runtime transfer archive."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/sonnet55_teammate_delivery_20261214'
DEST = OUT / 'LegalQA_Sonnet55_System_Part2_250_Full.zip'
TRANSFER = 'codex_handoff/TEAMMATE_SONNET55_250_MANIFEST.json'
CHUNK = 4 * 1024 * 1024


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(CHUNK), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.writing')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def status(phase, **extra):
    write_json(OUT / 'packaging_status.json', {'phase': phase, 'pid': os.getpid(),
                                             'updated_epoch': time.time(), **extra})


def credential_values():
    """Read only for exclusion checking; never emit values or copy env files."""
    result = set()
    key = re.compile(r'(?:API_?KEY|ACCESS_KEY|SECRET|PASSWORD|TOKEN)(?:$|_)', re.I)
    for name in ['.env', '.env.example']:
        path = ROOT / name
        if not path.exists():
            continue
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            if '=' not in line or line.lstrip().startswith('#'):
                continue
            field, value = line.split('=', 1)
            value = value.strip().strip('\"\'')
            if key.search(field) and len(value) >= 16 and not any(
                s in value.lower() for s in ['your_', 'your-', 'placeholder', 'example', 'change_me']
            ):
                result.add(value.encode('utf-8'))
    return result


def public_env(settings):
    mapping = {'LLM_PROVIDER': 'LLM_PROVIDER', 'OPENAI_BASE_URL': 'OPENAI_BASE_URL',
        'OPENAI_MODEL': 'OPENAI_MODEL', 'URL_QDRANT_LOCAL': 'URL_QDRANT_LOCAL',
        'EXIST_COLLECTION_NAME': 'EXIST_COLLECTION_NAME', 'MODEL_EMBEDDING': 'MODEL_EMBEDDING',
        'GENERATE_MODEL_EXTRACT': 'MODEL_EXTRACT', 'GENERATE_MODEL_TOKENIZER': 'TOKENIZER',
        'MODEL_RERANK': 'RERANK', 'PATH_PROMPT': 'YAML_PATH', 'PATH_INFOR': 'PATH_INFOR',
        'MAX_ITERATIONS': 'MAX_ITERATIONS', 'GRADER_THRESHOLD': 'GRADER_THRESHOLD',
        'HALLUCINATION_CHECK_ENABLED': 'HALLUCINATION_CHECK_ENABLED'}
    lines = ['# Sonnet250 public configuration. Fill your own key locally.']
    for env, field in mapping.items():
        value = settings[field]
        if isinstance(value, bool):
            value = str(value).lower()
        lines.append(env + '=' + str(value))
    lines += ['TORCH_DEVICE=cuda', 'OPENAI_API_KEY=', 'TAVILY_API_KEY=']
    return ('\n'.join(lines) + '\n').encode('utf-8')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        raise FileExistsError('Refusing to overwrite an existing delivery archive')
    transfer = json.loads((ROOT / TRANSFER).read_text(encoding='utf-8'))
    selected = set(transfer['files']) | {TRANSFER}
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode('utf-8').split('\0')
    excluded = []
    for name in tracked:
        if not name:
            continue
        path = Path(name)
        if (path.name.startswith('.env') or path.suffix.lower() in {'.db', '.sqlite', '.sqlite3', '.bak'}
                or (path.suffix.lower() == '.log' and path.parts[0] != 'dataset')):
            excluded.append(name)
            continue
        selected.add(path.as_posix())
    selected.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'evaluation_tools').glob('*.py'))
    selected.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'codex_handoff').glob('*') if p.is_file())
    selected.add('AGENTS.md')
    if (ROOT/'docs/Report.pdf').is_file():
        selected.add('docs/Report.pdf')
    assert all(not Path(p).is_absolute() and '..' not in Path(p).parts for p in selected)
    assert all(not any(v in Path(p).parts for v in ['.git', '.venv', '__pycache__']) for p in selected)
    assert not any(Path(p).name.startswith('.env') for p in selected)
    assert not any(Path(p).suffix.lower() in {'.db', '.sqlite', '.sqlite3', '.bak'} for p in selected)
    assert not any(Path(p).suffix.lower() == '.log' and Path(p).parts[0] != 'dataset' for p in selected)

    status('verifying_inputs', files=len(selected))
    for name, expected in transfer['files'].items():
        assert sha(ROOT/name) == expected, 'Transfer file changed: ' + name
    secrets = credential_values()
    # High confidence credential patterns; never print the match or its value.
    pattern = re.compile(rb'(?<![A-Za-z0-9])(?:sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{25,}|AKIA[A-Z0-9]{16})(?![A-Za-z0-9])')
    text_ext = {'.py', '.md', '.json', '.yaml', '.yml', '.txt', '.html', '.js', '.ipynb', '.sql', '.sh', '.csv'}
    sanitized = {}
    redactions = []
    for name in sorted(selected):
        p = ROOT/name
        assert p.is_file(), 'Missing archive input: ' + name
        if p.suffix.lower() not in text_ext or p.stat().st_size > 32*1024**2:
            continue
        data = p.read_bytes()
        if any(secret in data for secret in secrets) or pattern.search(data):
            if name in transfer['files']:
                status('blocked_credential_match', path=name)
                raise ValueError('Protected runtime input contains credential-like content: ' + name)
            original_hash = hashlib.sha256(data).hexdigest()
            for secret in sorted(secrets, key=len, reverse=True):
                data = data.replace(secret, b'REDACTED_CREDENTIAL')
            data, count = pattern.subn(b'REDACTED_CREDENTIAL', data)
            assert not pattern.search(data) and not any(s in data for s in secrets)
            if p.suffix.lower() in {'.json', '.ipynb'}:
                json.loads(data)
            sanitized[name] = data
            redactions.append({'path': name, 'original_sha256': original_hash,
                'archive_sha256': hashlib.sha256(data).hexdigest(),
                'credential_pattern_replacements': count, 'local_file_modified': False})

    env = public_env(transfer['protected_settings'])
    assert b'OPENAI_MODEL=claude-sonnet-5-5' in env and b'OPENAI_API_KEY=\n' in env
    start = '''# Bắt đầu ở đây — Sonnet 5.5, System Phần 2

Đọc codex_handoff/TEAMMATE_SONNET55_250_RTX5060TI.md và manifest cùng thư mục.
Máy nhận: Windows, i9-14900K, RTX5060Ti, RAM32GB. Phạm vi223–472, đúng250 câu.
Model claude-sonnet-5-5; key/quota riêng, điền key vào.env của máy nhận.
Gói có source hiện tại, model cache và Qdrant snapshot. Không có.env, venv,
chat DB hoặc các run/checkpoint máy gửi. Frozen fixtures chỉ để calibration.
Predictions gốc trong source_research là artifact tham khảo, không dùng resume.
Runner tối ưu cho máy nhận cần được Codex triển khai/đo theo hướng dẫn.
Không chạy runner GPT cũ hoặc dùng lệnh mặc định full722.
PACKAGE_MANIFEST.json khóa từng file trong ZIP; SHA256 toàn ZIP đi kèm bên ngoài.
'''.encode('utf-8')
    generated = {**sanitized, '.env.example': env,
        'runs/gpt6sol_20261211/teammate_runtime/public_runtime.env.example': env,
        'START_HERE_SONNET55.md': start}
    selected -= set(generated)
    total_bytes = sum((ROOT/p).stat().st_size for p in selected) + sum(map(len, generated.values()))
    entries = {}
    fd, temporary = tempfile.mkstemp(prefix='sonnet250_', suffix='.partial', dir=OUT)
    os.close(fd)
    partial = Path(temporary)
    written = 0
    status('compressing', files=len(selected)+len(generated), input_bytes=total_bytes)
    with zipfile.ZipFile(partial, 'w', zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as z:
        for index, name in enumerate(sorted(selected), 1):
            p = ROOT/name
            h = hashlib.sha256()
            size = 0
            with p.open('rb') as source, z.open(name, 'w', force_zip64=True) as target:
                for block in iter(lambda: source.read(CHUNK), b''):
                    target.write(block)
                    h.update(block)
                    size += len(block)
            entries[name] = {'sha256': h.hexdigest(), 'bytes': size}
            if name in transfer['files']:
                assert entries[name]['sha256'] == transfer['files'][name], 'Input changed during packaging: ' + name
            written += size
            if index % 10 == 0 or size > 50*1024**2:
                status('compressing', completed_files=index, files=len(selected), input_bytes_done=written, input_bytes=total_bytes)
        for name, data in generated.items():
            z.writestr(name, data)
            entries[name] = {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
        manifest = {'schema': 1, 'purpose': 'Sonnet55 System250 source/runtime delivery',
            'scope': transfer['scope'], 'api': transfer['api'], 'files': entries,
            'exclusions': ['credentials/.env', '.venv', '.git', 'chat DB/backups', 'old benchmark outputs/checkpoints/logs'],
            'generated_public_env': True, 'tracked_files_excluded': excluded,
            'legacy_text_credential_redactions': redactions}
        z.writestr('PACKAGE_MANIFEST.json', json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8'))

    status('verifying_archive', files=len(entries)+1, zip_bytes=partial.stat().st_size)
    with zipfile.ZipFile(partial) as z:
        assert len(z.namelist()) == len(set(z.namelist())) == len(entries)+1
        assert set(z.namelist()) == set(entries) | {'PACKAGE_MANIFEST.json'}
        for index, (name, expected) in enumerate(entries.items(), 1):
            h = hashlib.sha256()
            size = 0
            with z.open(name) as f:
                for block in iter(lambda: f.read(CHUNK), b''):
                    h.update(block)
                    size += len(block)
            assert h.hexdigest() == expected['sha256'] and size == expected['bytes'], name
            if index % 30 == 0:
                status('verifying_archive', verified_files=index, files=len(entries)+1, zip_bytes=partial.stat().st_size)
        assert json.loads(z.read('PACKAGE_MANIFEST.json')) == manifest
        assert not any(Path(n).name == '.env' for n in z.namelist())
    status('hashing_archive', zip_bytes=partial.stat().st_size)
    checksum = sha(partial)
    partial.replace(DEST)
    DEST.with_name(DEST.name+'.sha256.txt').write_text(checksum+'  '+DEST.name+'\n', encoding='utf-8')
    report = {'state': 'completed', 'zip': str(DEST), 'bytes': DEST.stat().st_size,
        'files': len(entries)+1, 'sha256': checksum, 'member_crc_and_sha256_verified': True,
        'source_transfer_manifest_files_verified': len(transfer['files']),
        'credentials_scan_passed': True, 'api_calls': 0}
    write_json(OUT/'packaging_report.json', report)
    status('completed', **report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        status('failed', exception_class=type(exc).__name__)
        raise

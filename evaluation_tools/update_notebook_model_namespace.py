"""Change notebook model references while preserving recorded output bytes.

Reads the original namespace from the verified mirror manifest. Does not run
cells, upload weights, retrain models, or modify historical output/metadata.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'runs/hf_private_minhquang24'


def main():
    manifest = json.loads((DEST / 'manifest.json').read_text(encoding='utf-8'))
    owners = {e['source_repo'].split('/')[0] for e in manifest['models']}
    if len(owners) != 1:
        raise RuntimeError('Ambiguous original namespace')
    old, new = owners.pop(), manifest['namespace']
    receipt = {'old_namespace': old, 'new_namespace': new, 'files': [],
               'cell_outputs_and_metadata_unchanged': True,
               'notebooks_executed': False}
    decoder = json.JSONDecoder()
    prepared = []
    for path in sorted((ROOT / 'source_research').rglob('*.ipynb')):
        raw = path.read_bytes().decode('utf-8')
        before = json.loads(raw)
        expected = json.loads(raw)
        changed_cells = []
        for i, cell in enumerate(expected.get('cells', [])):
            src = cell.get('source', [])
            text = ''.join(src) if isinstance(src, list) else src
            if old not in text:
                continue
            cell['source'] = ([s.replace(old, new) for s in src]
                              if isinstance(src, list) else src.replace(old, new))
            changed_cells.append(i)
        if not changed_cells:
            continue
        replacements = []
        for match in re.finditer(r'"source"\s*:\s*', raw):
            value, end = decoder.raw_decode(raw, match.end())
            if isinstance(value, (str, list)):
                fragment = raw[match.end():end]
                if old in fragment:
                    replacements.append((match.end(), end, fragment.replace(old, new)))
        updated = raw
        for start, end, replacement in reversed(replacements):
            updated = updated[:start] + replacement + updated[end:]
        if json.loads(updated) != expected:
            raise RuntimeError(f'Change outside cell source detected: {path.name}')
        for original, changed in zip(before['cells'], expected['cells']):
            if {k: v for k, v in original.items() if k != 'source'} != {
                    k: v for k, v in changed.items() if k != 'source'}:
                raise RuntimeError('Recorded notebook content changed')
        prepared.append((path, raw.encode('utf-8'), updated.encode('utf-8')))
        receipt['files'].append({'path': path.relative_to(ROOT).as_posix(),
                                 'changed_source_cells': changed_cells})
    for path, original, replacement in prepared:
        if path.read_bytes() != original:
            raise RuntimeError('Notebook edited concurrently; stopped')
        path.write_bytes(replacement)
    output = DEST / 'notebook_namespace_receipt.json'
    if receipt['files'] or not output.exists():
        output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

"""Package only report sources/assets; preserve the source PDF and application."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / 'codex_handoff/overleaf_report_vi'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    audit = json.loads((PROJECT / 'provenance/structure_audit.json').read_text(encoding='utf-8'))
    assert audit['references_resolve'] and audit['source_pdf_unchanged']
    assert audit['replacement_glyphs'] == 0
    log = (PROJECT / 'main.log').read_text(encoding='utf-8', errors='replace')
    assert 'Output written on main.xdv' in log
    assert 'Overfull' not in log
    assert 'undefined references' not in log
    source_map = {
        'chapter_1': [8, 11], 'chapter_2': [12, 21],
        'chapter_3': [22, 46], 'chapter_4': [47, 51],
        'chapter_5': [52, 66], 'chapter_6': [67, 68],
        'references': [69, 73],
    }
    provenance = {
        'source_page_ranges_1based': source_map,
        'translation_scope': 'Six chapters, theoretical content, equations, figures and references; experimental sections updated.',
        'personal_information': 'Blank; original signature and cover logos not reproduced.',
        'compiler': 'Tectonic 0.17.0+20260731 (XeTeX); Overleaf target XeLaTeX',
        'local_compilation': 'success',
        'overfull_boxes': 0,
        'layout_review': 'All pages inspected on contact sheets; selected tables and front matter inspected at larger scale.',
        'remaining_log_messages': 'Underfull hbox in prose/bibliography; system Fontconfig config warning with explicit TeX font files working.',
        'llm_api_calls_for_report_authoring': 0,
        'original_pdf_modified': False,
        'application_code_modified_for_report_authoring': False,
        'legal_validity_newly_verified': False,
        'table23_method': '544 CrossEncoder + 178 Union; measured mixed results, not oracle best-of-two.',
        'table23A_included': False,
    }
    (PROJECT / 'provenance/build_validation.json').write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    files = sorted([*PROJECT.rglob('*.tex'), *(PROJECT / 'images').glob('*.png'),
                    *(PROJECT / 'provenance').glob('*.json'),
                    PROJECT / 'README_OVERLEAF.md', PROJECT / 'latexmkrc'])
    assert len(set(files)) == len(files)
    for path in files:
        if path.suffix in ('.tex', '.json', '.md'):
            text = path.read_text(encoding='utf-8')
            assert not re.search(r'\b(?:sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,})\b', text), path
    rows = [{'path': path.relative_to(PROJECT).as_posix(), 'bytes': path.stat().st_size,
             'sha256': digest(path)} for path in files]
    manifest = PROJECT / 'provenance/package_manifest.json'
    # Exclude a previous manifest from its own file/hash list.
    rows = [r for r in rows if r['path'] != 'provenance/package_manifest.json']
    manifest.write_text(json.dumps({'files': rows}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    files = [p for p in files if p != manifest] + [manifest]
    archive = ROOT / 'codex_handoff/Overleaf_Report_Vietnamese.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in files:
            z.write(path, path.relative_to(PROJECT).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert 'main.tex' in z.namelist()
        assert len([n for n in z.namelist() if n.endswith('.png')]) == 27
        assert not any(n.endswith(('.pdf', '.log', '.aux', '.xdv', '.env')) for n in z.namelist())
        for row in rows:
            assert hashlib.sha256(z.read(row['path'])).hexdigest() == row['sha256']
    preview = ROOT / 'codex_handoff/Report_Vietnamese_Preview.pdf'
    shutil.copyfile(PROJECT / 'main.pdf', preview)
    print(json.dumps({'archive': str(archive), 'archive_files': len(files),
                      'archive_bytes': archive.stat().st_size, 'sha256': digest(archive),
                      'preview': str(preview), 'pages': audit['compiled_pdf_pages']}, indent=2))


if __name__ == '__main__':
    main()

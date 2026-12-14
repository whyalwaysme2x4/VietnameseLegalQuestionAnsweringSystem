"""Audit report structure/assets; render layout sheets without changing sources."""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tmp/pdf_extract_core'))
import pymupdf
from PIL import Image, ImageDraw, ImageOps

PROJECT = ROOT / 'codex_handoff/overleaf_report_vi'
TMP = ROOT / 'tmp/pdfs/overleaf_report_vi'


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    tex_files = list(PROJECT.rglob('*.tex'))
    combined = '\n'.join(p.read_text(encoding='utf-8') for p in tex_files)
    labels = [s for s in re.findall(r'\\label\{([^}]+)\}', combined) if '#' not in s]
    labels += ['fig:' + s for s in re.findall(
        r'\\sourcefigure(?:\[[^\]]+\])?\{\d+\}.*\}\{([^}]+)\}', combined)]
    refs = re.findall(r'\\ref\{([^}]+)\}', combined)
    bibitems = re.findall(r'\\bibitem\{([^}]+)\}', combined)
    citations = [item for group in re.findall(r'\\cite\{([^}]+)\}', combined) for item in group.split(',')]
    assert len(labels) == len(set(labels))
    assert set(refs) <= set(labels), set(refs) - set(labels)
    assert set(citations) <= set(bibitems)
    assert len(bibitems) == 41
    assert len(re.findall(r'\\begin\{table\}', combined)) == 23
    assert len(re.findall(r'\\begin\{equation\}', combined)) == 17
    figures = re.findall(r'\\sourcefigure(?:\[[^\]]+\])?\{(\d+)\}', combined)
    assert sorted(map(int, figures)) == list(range(1, 28))
    assert '23A' not in combined
    for source in tex_files:
        for filename in re.findall(r'\\input\{([^}]+)\}', source.read_text(encoding='utf-8')):
            assert (PROJECT / (filename + '.tex')).is_file(), filename
    assert all((PROJECT / f'images/figure_{n:02d}.png').is_file() for n in range(1, 28))
    src = ROOT / 'docs/Report.pdf'
    original = json.loads((PROJECT / 'provenance/source.json').read_text(encoding='utf-8'))
    assert hashlib.sha256(src.read_bytes()).hexdigest() == original['sha256']
    canvas = Image.new('RGB', (1500, 9*260), '#ddd')
    draw = ImageDraw.Draw(canvas)
    for i, p in enumerate(sorted((PROJECT / 'images').glob('figure_*.png'))):
        im = Image.open(p).convert('RGB')
        canvas.paste(ImageOps.contain(im, (480, 225)), ((i % 3)*500+10, (i//3)*260+28))
        draw.text(((i % 3)*500+10, (i//3)*260+6), p.stem, fill='black')
    canvas.save(TMP / 'original_figures.png')
    report = {'chapters': len(re.findall(r'\\chapter\{', combined)), 'tables': 23,
              'figures': 27, 'equations': 17, 'bibliography_entries': 41,
              'references_resolve': True, 'source_pdf_unchanged': True,
              'source_files': len(tex_files), 'table23A_present': False}
    pdf = PROJECT / 'main.pdf'
    if pdf.exists():
        doc = pymupdf.open(pdf)
        report['compiled_pdf_pages'] = len(doc)
        page_data = []
        sheet_size = 12
        for group_start in range(0, len(doc), sheet_size):
            sheet = Image.new('RGB', (1600, 4*600), '#ddd')
            drawing = ImageDraw.Draw(sheet)
            for j, i in enumerate(range(group_start, min(group_start+sheet_size, len(doc)))):
                page = doc[i]
                pix = page.get_pixmap(matrix=pymupdf.Matrix(1, 1))
                im = Image.frombytes('RGB', [pix.width, pix.height], pix.samples)
                sheet.paste(ImageOps.contain(im, (390, 565)), ((j % 4)*400, (j//4)*600+25))
                drawing.text(((j % 4)*400+8, (j//4)*600+4), f'Page {i+1}', fill='black')
                text = page.get_text()
                page_data.append({'page': i+1, 'text_characters': len(text),
                                  'replacement_glyphs': text.count('\ufffd')})
                if i in (0, 2) or any(f'Bảng {n}' in text for n in (14, 15, 16, 17, 18, 19, 20, 21, 22, 23)):
                    page.get_pixmap(matrix=pymupdf.Matrix(1.7, 1.7)).save(TMP / f'detail_{i+1:03d}.png')
            sheet.save(TMP / f'pages_{group_start+1:03d}_{min(group_start+sheet_size,len(doc)):03d}.png')
        report['replacement_glyphs'] = sum(p['replacement_glyphs'] for p in page_data)
        (TMP / 'page_inventory.json').write_text(json.dumps(page_data, indent=2)+'\n', encoding='utf-8')
    (PROJECT / 'provenance/structure_audit.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

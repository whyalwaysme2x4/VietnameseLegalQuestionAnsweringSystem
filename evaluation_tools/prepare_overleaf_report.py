"""Extract original figure assets and record page lineage; source PDF read-only."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tmp/pdf_extract_core'))
import pymupdf

DEST = ROOT / 'codex_handoff/overleaf_report_vi'
SRC = ROOT / 'docs/Report.pdf'


def main():
    (DEST / 'images').mkdir(parents=True, exist_ok=True)
    (DEST / 'chapters').mkdir(exist_ok=True)
    (DEST / 'tables').mkdir(exist_ok=True)
    (DEST / 'provenance').mkdir(exist_ok=True)
    doc = pymupdf.open(SRC)
    figures = []
    for i, page in enumerate(doc):
        if i == 0:  # Do not reproduce names, university logos, or signature.
            continue
        for image in page.get_image_info(xrefs=True):
            number = len(figures) + 1
            rect = pymupdf.Rect(image['bbox'])
            output = DEST / 'images' / f'figure_{number:02d}.png'
            pixmap = pymupdf.Pixmap(doc, image['xref'])
            masks = {item[0]: item[1] for item in page.get_images(full=True)}
            mask = masks.get(image['xref'], 0)
            if mask:
                pixmap = pymupdf.Pixmap(pixmap, pymupdf.Pixmap(doc, mask))
            if pixmap.colorspace and pixmap.colorspace.n > 3:
                pixmap = pymupdf.Pixmap(pymupdf.csRGB, pixmap)
            pixmap.save(output)
            figures.append({'figure': number, 'source_pdf_page': i+1,
                            'bbox': list(rect), 'source_xref': image['xref'],
                            'file': str(output.relative_to(DEST)),
                            'sha256': hashlib.sha256(output.read_bytes()).hexdigest()})
    assert len(figures) == 27
    (DEST / 'provenance/figure_sources.json').write_text(
        json.dumps(figures, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    (DEST / 'provenance/source.json').write_text(json.dumps({
        'source': 'docs/Report.pdf',
        'sha256': hashlib.sha256(SRC.read_bytes()).hexdigest(),
        'pdf_pages': len(doc), 'figures': len(figures),
        'original_author': 'Bùi Văn Huy',
        'translation': 'Vietnamese; experimental sections updated from saved runs',
        'personal_frontmatter': 'blank',
        'source_pdf_modified': False,
    }, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print('Extracted 27 original figures, source PDF unchanged.')


if __name__ == '__main__':
    main()

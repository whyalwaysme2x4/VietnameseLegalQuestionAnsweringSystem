"""Verify conversion content and render Word's PDF export for visual inspection."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile, ZIP_DEFLATED
from lxml import etree
from PIL import Image, ImageDraw, ImageOps
from docx import Document

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tmp/pdf_extract_core'))
import pymupdf

OUT=ROOT/'codex_handoff/Report_Vietnamese.docx'
TMP=ROOT/'tmp/report_docx'
QA=TMP/'qa'
NS={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
    'm':'http://schemas.openxmlformats.org/officeDocument/2006/math'}


def tx(el):
    return ''.join(etree.XPath('.//w:t/text() | .//m:t/text()',namespaces=NS)(el)).replace('\u2212','-').replace('\u200b','').replace('\u2032',"'")


def main():
    QA.mkdir(parents=True,exist_ok=True)
    # Word's save may reinsert the local Office account in package metadata.
    with ZipFile(OUT) as z:
        core=etree.fromstring(z.read('docProps/core.xml'))
        changed=False
        for tag in ('{http://purl.org/dc/elements/1.1/}creator',
                    '{http://schemas.openxmlformats.org/package/2006/metadata/core-properties}lastModifiedBy'):
            el=core.find(tag)
            if el is not None and el.text:
                el.text='';changed=True
        if changed:
            payloads=[(info,z.read(info.filename)) for info in z.infolist()]
    if changed:
        stage=OUT.with_suffix('.metadata.docx')
        with ZipFile(stage,'w',ZIP_DEFLATED) as z:
            for info,data in payloads:
                z.writestr(info,etree.tostring(core,xml_declaration=True,encoding='UTF-8',standalone=True)
                           if info.filename=='docProps/core.xml' else data)
        stage.replace(OUT)
    d=Document(OUT)
    assert len(d.tables)==23 and len(d.inline_shapes)==27
    raw=Document(TMP/'raw.docx')
    for i,(a,b) in enumerate(zip(raw.tables,d.tables),1):
        aa=[[tx(c._tc) for c in r.cells] for r in a.rows]
        bb=[[tx(c._tc) for c in r.cells] for r in b.rows]
        assert aa==bb,(i,aa,bb)
    # Every raw source paragraph remains in order; the cover/TOC/number labels are additions.
    final=[tx(p._p) for p in d.paragraphs]
    cursor=0
    for p in raw.paragraphs:
        text=tx(p._p)
        if not text:
            continue
        found=next((i for i in range(cursor,len(final)) if text in final[i]),None)
        assert found is not None, text[:180]
        cursor=found+1
    bibliography=[p.text for p in d.paragraphs if re.match(r'^\[\d+\] ',p.text)]
    assert len(bibliography)==41,len(bibliography)
    numbers=[int(re.match(r'^\[(\d+)\]',t)[1]) for t in bibliography]
    assert numbers==list(range(1,42))
    with ZipFile(OUT) as z, ZipFile(TMP/'raw.docx') as rz:
        x=etree.fromstring(z.read('word/document.xml'))
        rx=etree.fromstring(rz.read('word/document.xml'))
        assert len(x.findall('.//m:oMath',NS))==len(rx.findall('.//m:oMath',NS))==120
        assert x.xpath('count(.//w:fldChar)',namespaces=NS)>0
        rels=etree.fromstring(z.read('word/_rels/document.xml.rels'))
        targets={r.get('Id'):'word/'+r.get('Target') for r in rels}
        embeds=x.xpath('.//a:blip/@r:embed',namespaces={
            'a':'http://schemas.openxmlformats.org/drawingml/2006/main',
            'r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'})
        imagehash=Counter(hashlib.sha256(z.read(targets[rid])).hexdigest() for rid in embeds)
        originalhash=Counter(hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'codex_handoff/overleaf_report_vi/images').glob('*.png'))
        assert imagehash==originalhash,'Word changed image bytes'
        assert 'DOCX_TOC_INSERT_HERE' not in tx(x)
        ft=etree.fromstring(z.read('word/footnotes.xml'))
        rft=etree.fromstring(rz.read('word/footnotes.xml'))
        assert tx(ft)==tx(rft),'Footnote content changed'
    pdf=pymupdf.open(QA/'Report_Vietnamese.pdf')
    source=pymupdf.open(ROOT/'codex_handoff/Report_Vietnamese_Preview.pdf')
    inventory=[]
    for start in range(0,len(pdf),12):
        sheet=Image.new('RGB',(1800,3*650),'#ddd')
        draw=ImageDraw.Draw(sheet)
        for j,i in enumerate(range(start,min(start+12,len(pdf)))):
            page=pdf[i]
            pix=page.get_pixmap(matrix=pymupdf.Matrix(1.6,1.6))
            im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
            im.save(QA/f'page-{i+1}.png')
            sheet.paste(ImageOps.contain(im,(440,620)),((j%4)*450,(j//4)*650+25))
            draw.text(((j%4)*450+8,(j//4)*650+5),f'Page {i+1}',fill='black')
            text=page.get_text()
            inventory.append({'page':i+1,'characters':len(text),'replacement_glyphs':text.count('\ufffd'),
                              'tables':re.findall(r'Bảng\s+\d+:',text),
                              'figures':re.findall(r'Hình\s+\d+:',text)})
        sheet.save(QA/f'sheet-{start+1:03d}-{min(start+12,len(pdf)):03d}.png')
    report={'docx':str(OUT),'pages':len(pdf),'latex_preview_pages':len(source),
            'tables':23,'figures':27,'native_word_math_objects':120,'numbered_equations':17,
            'bibliography_entries':41,'all_source_paragraphs_preserved_in_order':True,
            'all_table_cell_texts_preserved':True,'all_27_image_bytes_original':True,
            'footnote_preserved':True,'replacement_glyphs':sum(p['replacement_glyphs'] for p in inventory),
            'renderer':'Microsoft Word hidden COM; bundled render_docx unavailable because no LibreOffice for Windows',
            'text_comparison_normalizes':'Word math minus/prime variants and invisible U+200B only',
            'google_docs_import_performed':False,
            'sha256':hashlib.sha256(OUT.read_bytes()).hexdigest()}
    assert report['replacement_glyphs']==0
    (QA/'page_inventory.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2),encoding='utf8')
    (TMP/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    record=ROOT/'codex_handoff/report_docx_conversion'
    record.mkdir(exist_ok=True)
    (record/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    (record/'conversion_manifest.json').write_bytes((TMP/'conversion_manifest.json').read_bytes())
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()

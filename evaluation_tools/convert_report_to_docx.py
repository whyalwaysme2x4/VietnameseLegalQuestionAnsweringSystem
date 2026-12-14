"""Convert the frozen Vietnamese LaTeX report to editable DOCX, locally.

Run with the bundled document Python; no model/API/benchmark changes.
"""
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / 'codex_handoff/overleaf_report_vi'
TMP = ROOT / 'tmp/report_docx'
PANDOC = ROOT / 'tmp/report_docx_tools/pandoc/pandoc-3.14/pandoc.exe'
OUT = ROOT / 'codex_handoff/Report_Vietnamese.docx'


def group(text, start):
    assert text[start] == '{'
    depth = 0
    for i in range(start, len(text)):
        if text[i] == '{':
            depth += 1
        elif text[i] == '}':
            depth -= 1
            if not depth:
                return text[start+1:i], i+1
    raise ValueError('Unclosed group')


def walk(x):
    if isinstance(x, dict):
        yield x
        for v in x.values():
            yield from walk(v)
    elif isinstance(x, list):
        for v in x:
            yield from walk(v)


def plain(x):
    if isinstance(x, dict):
        if x.get('t') in ('Str', 'Code', 'Math'):
            return x['c'] if isinstance(x['c'], str) else x['c'][-1]
        if x.get('t') in ('Space', 'SoftBreak', 'LineBreak'):
            return ' '
        return plain(x.get('c', []))
    if isinstance(x, list):
        return ''.join(plain(v) for v in x)
    return ''


def inlines(text):
    out = []
    for word in text.split():
        if out:
            out.append({'t': 'Space'})
        out.append({'t': 'Str', 'c': word})
    return out


def prepare():
    TMP.mkdir(parents=True, exist_ok=True)
    tex = (ROOT / 'codex_handoff/report_vi_single.tex').read_text(encoding='utf-8')
    aux = (PROJECT / 'main.aux').read_text(encoding='utf-8')
    labels = dict(re.findall(r'\\newlabel\{([^}]+)\}\{\{([^}]+)\}', aux))
    tex = re.sub(r'\\ref\{([^}]+)\}', lambda m: labels[m[1]], tex)
    tex = re.sub(r'\\cite\{([^}]+)\}', lambda m: '[' + ', '.join(
        v.removeprefix('ref') for v in m[1].split(',')) + ']', tex)
    tex = re.sub(r'\\makebox\[[^\]]+\]\{\\hrulefill\}', lambda m: r'\_' * 12, tex)
    tex = tex.replace(r'\begin{thebibliography}{99}', r'\chapter*{Tài liệu tham khảo}')
    tex = tex.replace(r'\end{thebibliography}', '')
    tex = re.sub(r'\\bibitem\{ref(\d+)\}', lambda m: r'\par\textnormal{[' + m[1] + ']} ', tex)
    tex = re.sub(r'\\shortstack\{([^{}]*)\}', lambda m: '{' + m[1].replace(r'\\', ' ') + '}', tex)
    # Convert custom tabularx columns to standard LaTeX columns understood by Pandoc.
    marker = r'\begin{tabularx}{\linewidth}'
    start = 0
    while (pos := tex.find(marker, start)) >= 0:
        spec, end = group(tex, pos + len(marker))
        spec = re.sub(r'L\{([^}]+)\}', r'p{\1}', spec)
        spec = spec.replace('Y', 'l')
        replacement = r'\begin{tabular}{' + spec + '}'
        tex = tex[:pos] + replacement + tex[end:]
        start = pos + len(replacement)
    tex = tex.replace(r'\end{tabularx}', r'\end{tabular}')
    (TMP / 'prepared.tex').write_text(tex, encoding='utf-8')
    subprocess.run([str(PANDOC), str(TMP/'prepared.tex'), '-f', 'latex', '-t', 'json',
                    '-o', str(TMP/'parsed.json')], check=True, cwd=PROJECT)
    ast = json.loads((TMP/'parsed.json').read_text(encoding='utf-8'))
    # The cover's table is purely layout. Replace this cover in the Word builder.
    assert ast['blocks'][0]['t'] == 'Div'
    ast['blocks'] = ast['blocks'][1:]
    stats = Counter(n.get('t') for n in walk(ast))
    assert stats['Table'] == 23, stats
    assert stats['Image'] == 27, stats
    headers = [n for n in walk(ast) if n.get('t') == 'Header']
    counts = [0] * 5
    numbered = 0
    for h in headers:
        level, attr, title = h['c']
        if 'unnumbered' in attr[1]:
            continue
        counts[level-1] += 1
        counts[level:] = [0] * (5-level)
        prefix = '.'.join(str(v) for v in counts[:level])
        if level == 1:
            numbered += 1
            prefix = 'Chương ' + prefix
        h['c'][2] = inlines(prefix) + [{'t':'Space'}] + title
    assert numbered == 6
    table_no = 0
    for n in walk(ast):
        if n.get('t') == 'Table':
            table_no += 1
            # Caption is [short caption, blocks].
            caption = n['c'][1][1]
            assert caption
            caption[0]['c'] = inlines(f'Bảng {table_no}:') + [{'t':'Space'}] + caption[0]['c']
    figures = [n for n in walk(ast) if n.get('t') == 'Figure']
    for i, fig in enumerate(figures, 1):
        caption = fig['c'][1][1]
        caption[0]['c'] = inlines(f'Hình {i}:') + [{'t':'Space'}] + caption[0]['c']
    # Preserve exact numbered equation labels. The unnumbered pipeline diagram remains unnumbered.
    numbered_math = [m for m in re.finditer(r'\\begin\{equation\}([\s\S]*?)\\end\{equation\}', tex)]
    assert len(numbered_math) == 17
    eq_idx = 0
    eq_manifest = []
    for n in walk(ast):
        if n.get('t') == 'Math' and n['c'][0]['t'] == 'DisplayMath':
            math = n['c'][1]
            # The only unnumbered display is the Planner -> Final workflow.
            if r'\text{Planner}' in math or r'\mathrm{Planner}' in math:
                continue
            eq_idx += 1
            n['c'][1] = math + r'\tag{' + str(eq_idx) + '}'
            eq_manifest.append({'number': eq_idx, 'latex': math})
    assert eq_idx == 17, eq_idx
    (TMP/'equations.json').write_text(json.dumps(eq_manifest,ensure_ascii=False,indent=2), encoding='utf-8')
    (TMP/'converted.json').write_text(json.dumps(ast, ensure_ascii=False), encoding='utf-8')
    subprocess.run([str(PANDOC), str(TMP/'converted.json'), '-f', 'json', '-t', 'docx',
                    '--resource-path', str(PROJECT), '-o', str(TMP/'raw.docx')], check=True,cwd=PROJECT)
    manifest = {'source_tex_sha256': hashlib.sha256((ROOT/'codex_handoff/report_vi_single.tex').read_bytes()).hexdigest(),
                'ast_types': dict(stats), 'numbered_chapters': numbered,
                'tables': table_no, 'figures': len(figures), 'numbered_equations': eq_idx}
    (TMP/'conversion_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(manifest,ensure_ascii=False,indent=2))


def build_word():
    from docx import Document
    from docx.enum.style import WD_STYLE_TYPE
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
    from docx.enum.section import WD_SECTION_START
    from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    doc = Document(TMP/'raw.docx')
    for style in doc.styles:
        if style.type in (WD_STYLE_TYPE.PARAGRAPH, WD_STYLE_TYPE.CHARACTER):
            style.font.name = 'Times New Roman'
            style.font.color.rgb = RGBColor(0,0,0)
            style.font.size = Pt(12)
            for fonts in style.element.findall('.//' + qn('w:rFonts')):
                for attribute in ('asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme'):
                    fonts.attrib.pop(qn('w:'+attribute),None)
    for name in ('Normal', 'Body Text', 'First Paragraph', 'Compact'):
        s = doc.styles[name]
        s.paragraph_format.line_spacing = 1.15
        s.paragraph_format.space_after = Pt(5)
        s.paragraph_format.space_before = Pt(0)
        s.paragraph_format.first_line_indent = Cm(.5)
        s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for level, size in ((1,18),(2,14),(3,12),(4,12)):
        s = doc.styles[f'Heading {level}']
        s.font.size = Pt(size)
        s.font.bold = True
        s.paragraph_format.space_before = Pt(18 if level == 1 else 12)
        s.paragraph_format.space_after = Pt(10 if level == 1 else 7)
        s.paragraph_format.first_line_indent = Cm(0)
        s.paragraph_format.keep_with_next = True
        s.paragraph_format.page_break_before = level == 1
        s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    if 'Front Heading' not in doc.styles:
        s = doc.styles.add_style('Front Heading',WD_STYLE_TYPE.PARAGRAPH)
        s.base_style = doc.styles['Heading 1']
        out = OxmlElement('w:outlineLvl'); out.set(qn('w:val'),'9')
        s.element.get_or_add_pPr().append(out)
    for name in ('Caption','Image Caption','Table Caption'):
        if name in doc.styles:
            s = doc.styles[name]
            s.font.size = Pt(10.5)
            s.font.italic = False
            s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            s.paragraph_format.first_line_indent = Cm(0)
            s.paragraph_format.space_before = Pt(5)
            s.paragraph_format.space_after = Pt(7)
    for name in ('Verbatim Char','Source Code'):
        if name in doc.styles:
            doc.styles[name].font.name = 'Consolas'
            doc.styles[name].font.size = Pt(10)
    for name in ('Footnote Text','Footnote Reference'):
        if name in doc.styles:
            doc.styles[name].font.size = Pt(9)
    # The Pandoc writer discards TeX tag numbers, so place them as real Word text.
    equation_no = 0
    for p in doc.paragraphs:
        maths = p._p.findall(qn('m:oMathPara'))
        if maths:
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_together = True
            contents = ''.join(p._p.itertext())
            if 'Planner' in contents:
                continue
            equation_no += 1
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.tab_stops.add_tab_stop(Cm(7.2),WD_TAB_ALIGNMENT.CENTER)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(15.5),WD_TAB_ALIGNMENT.RIGHT)
            tab = OxmlElement('w:r'); t = OxmlElement('w:tab'); tab.append(t)
            p._p.insert(1,tab)
            for mp in maths:
                idx = list(p._p).index(mp)
                for om in list(mp):
                    if om.tag == qn('m:oMath'):
                        p._p.insert(idx,om); idx += 1
                p._p.remove(mp)
            r = p.add_run('\t(' + str(equation_no) + ')'); r.font.size = Pt(10.5)
        if p.text.startswith('Bảng '):
            p.paragraph_format.keep_with_next = True
        elif p.text.startswith('Hình '):
            p.paragraph_format.keep_with_next = False
        if p._p.findall('.//' + qn('w:drawing')):
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
        if p.text in ('Lời cảm ơn','Tóm tắt'):
            p.style = doc.styles['Front Heading']
        if p.text.startswith('Sinh viên:'):
            p.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.RIGHT
        if re.match(r'^\[\d+\] ',p.text):
            p.paragraph_format.first_line_indent = Cm(-.7)
            p.paragraph_format.left_indent = Cm(.7)
            p.paragraph_format.space_after = Pt(7)
            for r in p.runs:
                r.font.size = Pt(10.5)
    assert equation_no == 17
    for shape in doc.inline_shapes:
        ratio = min(1, Cm(14.8)/shape.width, Cm(18)/shape.height)
        shape.width = int(shape.width*ratio)
        shape.height = int(shape.height*ratio)
    widths = {
        1:[2.3,13.2],2:[7.2,8.3],3:[7.2,8.3],4:[2.3,13.2],5:[3,12.5],6:[7.2,8.3],7:[7.2,8.3],
        8:[2.2,6,2,5.3],9:[2.6,5.3,2,5.6],10:[2.7,3.5,9.3],11:[7.5,4,4],12:[7.5,4,4],
        13:[3,6.25,6.25],14:[5.5,2,2,2,2,2],15:[4.5,2.2,2.2,2.2,2.2,2.2],16:[3.5,2,2,2,2,2,2],
        17:[11,4.5],18:[7.4,2,2,2,2.1],19:[7.4,2,2,2,2.1],20:[5.5,2.4,2.4,2.4,2.8],
        21:[5.5,2.4,2.4,2.4,2.8],22:[3.7,4.3,7.5],23:[6.5,1.5,2.5,2.5,2.5],
    }
    if 'Table Grid' not in doc.styles:
        doc.styles.add_style('Table Grid', WD_STYLE_TYPE.TABLE)
    for index, table in enumerate(doc.tables,1):
        ws = widths[index]
        assert len(table.columns) == len(ws), (index,len(table.columns))
        table.autofit = False
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.style = 'Table Grid'
        for col,w in zip(table.columns,ws):
            col.width = Cm(w)
        pr = table._tbl.tblPr
        bord = pr.find(qn('w:tblBorders'))
        if bord is not None:
            pr.remove(bord)
        bord = OxmlElement('w:tblBorders')
        for edge in ('top','left','bottom','right','insideH','insideV'):
            el=OxmlElement('w:'+edge); el.set(qn('w:val'),'single'); el.set(qn('w:sz'),'4'); el.set(qn('w:color'),'B7B7B7'); bord.append(el)
        pr.append(bord)
        for i,row in enumerate(table.rows):
            trpr = row._tr.get_or_add_trPr()
            cant=OxmlElement('w:cantSplit'); trpr.append(cant)
            if i == 0:
                repeat=OxmlElement('w:tblHeader'); trpr.append(repeat)
            for j,cell in enumerate(row.cells):
                cell.width = Cm(ws[j])
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                cp=cell._tc.get_or_add_tcPr()
                margins=OxmlElement('w:tcMar')
                for edge,twips in (('top',70),('bottom',70),('left',80),('right',80)):
                    e=OxmlElement('w:'+edge);e.set(qn('w:w'),str(twips));e.set(qn('w:type'),'dxa');margins.append(e)
                cp.append(margins)
                if i==0:
                    shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'EDEDED');cp.append(shade)
                for p in cell.paragraphs:
                    p.paragraph_format.first_line_indent=Cm(0)
                    p.paragraph_format.left_indent=Cm(0)
                    p.paragraph_format.space_before=Pt(0)
                    p.paragraph_format.space_after=Pt(2)
                    p.paragraph_format.line_spacing=1.05
                    p.paragraph_format.keep_with_next=i < len(table.rows)-1
                    p.paragraph_format.keep_together=True
                    p.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.LEFT if j==0 or index in (1,2,3,4,5,6,7,8,9,10,13,22) else WD_ALIGN_PARAGRAPH.CENTER
                    for r in p.runs:
                        r.font.size=Pt(9 if index in (14,15,16) else 10.5)
                        if i==0:
                            r.font.bold=True
    # Restore the original blank cover information, without a layout table.
    anchor=doc.paragraphs[0]
    def cover(text='',size=12,bold=False,after=8,before=0):
        p=anchor.insert_paragraph_before(text)
        p.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent=Cm(0)
        p.paragraph_format.space_before=Pt(before)
        p.paragraph_format.space_after=Pt(after)
        p.paragraph_format.keep_with_next=False
        for r in p.runs:
            r.font.size=Pt(size);r.font.bold=bold
        return p
    cover('________________________________________',after=8)
    cover('________________________________________',after=85)
    p=cover('ĐỒ ÁN TỐT NGHIỆP',20,True,after=28)
    p.style='Title'
    cover('Phát triển hệ thống hỏi đáp pháp luật tiếng Việt sử dụng sinh tăng cường truy xuất có tác tử và các mô hình ngôn ngữ tinh chỉnh',16,True,after=40)
    for label in ('Sinh viên','Mã số sinh viên','Email','Chương trình đào tạo','Lớp','Giảng viên hướng dẫn'):
        p=cover(label+':\t________________________________',11,after=12)
        p.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.left_indent=Cm(1)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(5))
    cover('________________, tháng ______ năm ______',11,before=65,after=0)
    # A native TOC will be inserted by Word before the first numbered chapter.
    chapter1=next(p for p in doc.paragraphs if p.text.startswith('Chương 1 '))
    toc_title=chapter1.insert_paragraph_before('Mục lục','Front Heading')
    toc=chapter1.insert_paragraph_before('DOCX_TOC_INSERT_HERE')
    # Move the section breaks generated by python-docx into the two boundaries.
    doc.add_section(WD_SECTION_START.NEW_PAGE)
    br=doc._element.body[-2]
    chapter1._p.addprevious(br)
    doc.add_section(WD_SECTION_START.NEW_PAGE)
    br=doc._element.body[-2]
    anchor._p.addprevious(br)
    for i,section in enumerate(doc.sections):
        section.page_width=Cm(21);section.page_height=Cm(29.7)
        section.left_margin=Cm(3);section.right_margin=Cm(2.5)
        section.top_margin=Cm(2.5);section.bottom_margin=Cm(2.5)
        section.header_distance=Cm(1.3);section.footer_distance=Cm(1.3)
        section.different_first_page_header_footer=False
        sp=section._sectPr
        for e in list(sp):
            if e.tag in (qn('w:headerReference'),qn('w:footerReference')):
                sp.remove(e)
        pg=sp.find(qn('w:pgNumType'))
        if pg is None:
            pg=OxmlElement('w:pgNumType');sp.append(pg)
        pg.set(qn('w:fmt'),'lowerRoman' if i==1 else 'decimal');pg.set(qn('w:start'),'1')
        section.header.is_linked_to_previous=False
        section.footer.is_linked_to_previous=False
        hp=section.header.paragraphs[0];fp=section.footer.paragraphs[0]
        if i:
            hp.text='ĐỒ ÁN TỐT NGHIỆP\tGVHD: __________________'
            hp.paragraph_format.tab_stops.add_tab_stop(Cm(15.5),WD_TAB_ALIGNMENT.RIGHT)
            hp.paragraph_format.first_line_indent=Cm(0)
            for r in hp.runs:r.font.size=Pt(9)
            fp.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER
            fp.paragraph_format.first_line_indent=Cm(0)
            r=fp.add_run();field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');r._r.addnext(field)
    anchor.paragraph_format.page_break_before=False
    chapter1.paragraph_format.page_break_before=False
    doc.core_properties.author=''
    doc.core_properties.last_modified_by=''
    doc.core_properties.title='Hệ thống hỏi đáp pháp luật tiếng Việt sử dụng Agentic RAG và các mô hình ngôn ngữ tinh chỉnh'
    doc.core_properties.subject='Báo cáo tiếng Việt'
    doc.core_properties.comments=''
    doc.save(OUT)
    print('DOCX:',OUT)


if __name__ == '__main__':
    prepare()
    build_word()

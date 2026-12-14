"""Build report tables 17–23 from saved experiments; no API/model inference.

Run with the bundled document Python. Original reports/checkpoints are read-only.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'codex_handoff/report_tables_sonnet55'
BASE = ROOT / 'runs/sonnet55_original_full_20261213'
MIXED = ROOT / 'runs/system_722_union178_goldfix696_20261214'
CE = ROOT / 'runs/system_722_crossencoder_complete_20261214_190317'
SKILL = Path.home() / '.codex/plugins/cache/openai-primary-runtime/documents/26.1213.12000/skills/documents'
DOMAIN = {
    'honNhan_GiaDinh': 'Hôn nhân và gia đình',
    'giaoThong_VanTai': 'Giao thông vận tải',
    'giao_duc': 'Giáo dục',
    'laoDong_TienLuong': 'Lao động và tiền lương',
    'trachNhiem_HinhSu': 'Trách nhiệm hình sự',
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def equal(left, right):
    if isinstance(left, dict):
        assert set(left) == set(right), (set(left), set(right))
        for k in left:
            equal(left[k], right[k])
    elif isinstance(left, list):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            equal(a, b)
    elif isinstance(left, (float, int)) and not isinstance(left, bool):
        assert math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-10), (left, right)
    else:
        assert left == right, (left, right)


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def summarize(rows):
    assert len(rows) == 722
    assert {int(r['position']) for r in rows} == set(range(1, 723))
    result = {}
    for name in DOMAIN:
        sub = [r for r in rows if r['domain'] == name]
        result[name] = {'n': len(sub), **{
            metric: mean(float(r[metric]) for r in sub)
            for metric in ('cosine', 'rouge_l', 'token_f1')}}
    return {'by_domain': result, 'overall': {'n': len(rows), **{
        metric: mean(float(r[metric]) for r in rows)
        for metric in ('cosine', 'rouge_l', 'token_f1')}}}


def table(number, title, headers, rows, notes, sources):
    return {'number': number, 'title': title, 'headers': headers,
            'rows': rows, 'notes': notes, 'sources': sources}


def f(value):
    return f'{value:.4f}'


def data():
    planner_path = BASE / 'planner/planner_eval_report.json'
    pred_path = BASE / 'planner/planner_eval_predictions.json'
    planner_data = ROOT / 'source_research/Agentic_RAG/eval/planner_eval_dataset.json'
    retrieval_path = BASE / 'retrieval/retrieval_judge_report.json'
    retrieval_pred = BASE / 'retrieval/retrieval_judge_predictions.json'
    retrieval_data = ROOT / 'source_research/Eval_Retrieval/retrieval_eval_dataset.json'
    mixed_csv = MIXED / 'mixed_722_goldfix696_scored.csv'
    ce_csv = CE / 'crossencoder_722_scored.csv'
    protected = [planner_path, pred_path, planner_data, retrieval_path,
                 retrieval_pred, retrieval_data, mixed_csv, ce_csv,
                 MIXED / 'benchmark_report.json', CE / 'benchmark_report.json']
    source_hashes = {str(p.relative_to(ROOT)): sha(p) for p in protected}
    planner, predictions = read(planner_path), read(pred_path)
    p_dataset = read(planner_data)
    assert len(predictions) == 1000
    assert len({p['id'] for p in predictions}) == 1000
    assert {p['id'] for p in predictions} == {p['id'] for p in p_dataset}
    p_eval = native(ROOT / 'source_research/Agentic_RAG/eval/eval_planner.py', 'report_planner')
    recomputed = p_eval.score(predictions, p_dataset)
    for key in ('intent', 'tool', 'entities', 'needs_clarification', 'robustness', 'legal_by_domain'):
        equal(planner[key], recomputed[key])
    # Validate stored per-sample rewrite scores; do not load an embedding model.
    sims = [r['rewrite_sim'] for r in planner['per_sample'] if r.get('rewrite_sim') is not None]
    assert len(sims) == planner['rewritten_query']['n_compared'] == 1000
    equal(mean(sims), planner['rewritten_query']['mean_cosine_sim'])
    retrieval, r_predictions = read(retrieval_path), read(retrieval_pred)
    r_dataset = read(retrieval_data)
    assert len(r_predictions) == len(r_dataset) == 200
    assert len({r['id'] for r in r_predictions}) == 200
    assert {r['id'] for r in r_predictions} == {r['id'] for r in r_dataset}
    assert all(len(r['judged']) == 5 for r in r_predictions)
    r_eval = native(ROOT / 'source_research/Eval_Retrieval/eval_retrieval_llm_judge.py', 'report_retrieval')
    equal(retrieval, r_eval.score(r_predictions))
    checkpoint = BASE / 'retrieval/checkpoints/retrieval.sqlite3'
    with sqlite3.connect(checkpoint.resolve().as_uri() + '?mode=ro', uri=True) as db:
        assert db.execute('PRAGMA quick_check').fetchone()[0] == 'ok'
        steps = dict(db.execute('SELECT name,count(*) FROM steps WHERE active=1 GROUP BY name'))
        assert steps == {'retrieval_top5': 200}
        identity = json.loads(db.execute('SELECT value FROM meta WHERE key=?', ('identity',)).fetchone()[0])
        assert identity['pipeline']['settings']['OPENAI_MODEL'] == 'claude-sonnet-5-5'
    mixed_rows, ce_rows = csv_rows(mixed_csv), csv_rows(ce_csv)
    mixed, ce = summarize(mixed_rows), summarize(ce_rows)
    for report, folder in ((mixed, MIXED), (ce, CE)):
        existing = read(folder / 'benchmark_report.json')
        equal(report['overall'], existing['overall'])
        equal(report['by_domain'], existing['by_domain'])
    method_counts = Counter(r['selection_method'] for r in mixed_rows)
    mixed_receipt = read(MIXED / 'benchmark_report.json')
    assert mixed_receipt['methods'] == {'crossencoder_top5': 544, 'union_rrf5_cross5': 178}
    assert mixed_receipt['reference_version'] == 'goldfix696_v1'

    def source(p):
        return str(p.relative_to(ROOT)).replace('\\', '/')

    rs, ps = [source(retrieval_path)], [source(planner_path)]
    tables = []
    metrics = ['hit@1', 'hit@3', 'hit@5', 'mrr@5', 'ndcg@5', 'precision@5']
    labels = ['Hit@1', 'Hit@3', 'Hit@5', 'MRR@5', 'NDCG@5', 'Precision@5']
    tables.append(table('17', 'Kết quả tổng thể của bộ truy xuất tích hợp',
        ['Chỉ số', 'Kết quả'],
        [[label, f(retrieval['overall'][k])] for label, k in zip(labels, metrics)] +
        [[f'Recall@{k} sau RRF', 'Chưa đo'] for k in (10, 20, 50)],
        ['200 câu; top-5 sau CrossEncoder được Sonnet 5.5 đánh giá liên quan. '
         'Judge có max_tokens=512 theo cấu hình đã áp dụng cho lượt chạy.',
         'Ba Recall sau RRF chưa thể tính từ đầu ra lưu: checkpoint chỉ có top-5, '
         'không có pool RRF10/20/50. “Chưa đo” không có nghĩa là điểm 0.'], rs))
    tables.append(table('18', 'Kết quả truy xuất theo lĩnh vực pháp luật',
        ['Lĩnh vực', 'Hit@5', 'MRR@5', 'NDCG@5', 'Số câu'],
        [[DOMAIN[d], f(retrieval['by_domain'][d]['hit@5']),
          f(retrieval['by_domain'][d]['mrr@5']), f(retrieval['by_domain'][d]['ndcg@5']),
          str(retrieval['by_domain'][d]['n'])] for d in DOMAIN],
        ['Cùng 200 câu của Bảng 17; mỗi lĩnh vực có 40 câu.'], rs))
    tables.append(table('19', 'Kết quả truy xuất theo loại câu hỏi',
        ['Loại câu hỏi', 'Hit@5', 'MRR@5', 'Precision@5', 'Số câu'],
        [[label, f(retrieval['by_has_entities'][key]['hit@5']),
          f(retrieval['by_has_entities'][key]['mrr@5']),
          f(retrieval['by_has_entities'][key]['precision@5']),
          str(retrieval['by_has_entities'][key]['n'])]
         for key, label in [('with_entities', 'Có metadata/entities'), ('no_entities', 'Không có metadata/entities')]],
        ['Phân nhóm theo has_entities trong dataset, 100/100. Không sử dụng phân bố 114/86 của báo cáo gốc.'], rs))
    for num, title, key, classes in [
        ('20', 'Kết quả phân loại ý định của Planner', 'intent', p_eval.INTENT_CLASSES),
        ('21', 'Kết quả định tuyến công cụ của Planner', 'tool', p_eval.TOOL_CLASSES),
    ]:
        m = planner[key]
        rows = [[c, f(m['per_class'][c]['precision']), f(m['per_class'][c]['recall']),
                 f(m['per_class'][c]['f1']), str(m['per_class'][c]['support'])] for c in classes]
        rows.append(['Macro average', f(mean(m['per_class'][c]['precision'] for c in classes)),
                     f(mean(m['per_class'][c]['recall'] for c in classes)), f(m['macro_f1']), '1000'])
        notes = [f'Accuracy theo nhãn chính: {m["accuracy"]:.2%}.']
        if key == 'tool':
            web = Counter(r['web_search_enabled'] for r in predictions)
            notes += [f'Web OFF: {m["accuracy_web_off"]:.2%} (n={web[False]}); '
                      f'Web ON: {m["accuracy_web_on"]:.2%} (n={web[True]}).',
                      f'Accuracy chấp nhận tập tool thay thế: {m["accuracy_with_acceptable"]:.2%}; '
                      'được báo riêng, không thay thế accuracy theo nhãn chính.']
        tables.append(table(num, title, ['Nhãn', 'Precision', 'Recall', 'F1-score', 'Số mẫu'], rows, notes, ps))
    e, c, r = planner['entities'], planner['needs_clarification'], planner['robustness']
    dom_n = sum(v['n'] for v in planner['legal_by_domain'].values())
    dom_acc = sum(v['n'] * v['accuracy'] for v in planner['legal_by_domain'].values()) / dom_n
    tables.append(table('22', 'Trích xuất thông tin và độ ổn định của Planner',
        ['Hạng mục', 'Kết quả', 'Phạm vi / cách hiểu'], [
            ['Entities theo field', f'P={e["field_precision"]:.4f}; R={e["field_recall"]:.4f}; F1={e["field_f1"]:.4f}',
             f'TP={e["tp"]}; FP={e["fp"]}; FN={e["fn"]}.'],
            ['Entities exact-set-match', f'{e["exact_set_match"]:.2%}',
             f'{round(e["exact_set_match"] * e["exact_set_total"])}/{e["exact_set_total"]} mẫu có entity ở ít nhất một phía.'],
            ['Cần hỏi lại người dùng', f'P={c["precision"]:.4f}; R={c["recall"]:.4f}; F1={c["f1"]:.4f}',
             f'TP={c["tp"]}; FP={c["fp"]}; FN={c["fn"]}; TN={c["tn"]}.'],
            ['Chất lượng rewrite', f'{planner["rewritten_query"]["mean_cosine_sim"]:.4f}',
             'Mean cosine với reference rewrite, 1000 mẫu; embedding nội bộ.'],
            ['JSON parse thành công', f'{r["json_parse_success_rate"]:.2%}',
             'Theo bộ đếm scorer gốc; suy từ error/fallback, không phải kiểm tra lại raw JSON độc lập.'],
            ['Fallback', f'{r["fallback_rate"]:.2%}', '1/1000 mẫu; theo marker fallback của scorer gốc.'],
            ['Latency trung bình', f'{r["latency_ms_mean"]/1000:.3f} giây', 'Thời gian Planner lưu trong prediction.'],
            ['Latency p95', f'{r["latency_ms_p95"]/1000:.3f} giây', 'Không phải thời gian Full System.'],
            ['Routing trên mẫu legal theo domain', f'{dom_acc:.2%}',
             f'{dom_n} mẫu legal, 144/lĩnh vực; intent hợp lệ và tool thuộc tập chấp nhận.'],
        ], ['Latency lấy từ các lần chạy có resume/cache; không phải một lượt đo latency mới liên tục. '
            'Không đo consistency nhiều lần vì lượt này chỉ có một prediction cho mỗi mẫu.'], ps))

    def system_table(number, title, result, notes, folder):
        rows = [[DOMAIN[d], str(result['by_domain'][d]['n']),
                 *[f(result['by_domain'][d][k]) for k in ('cosine', 'rouge_l', 'token_f1')]] for d in DOMAIN]
        rows.append(['Toàn bộ', '722', *[f(result['overall'][k]) for k in ('cosine', 'rouge_l', 'token_f1')]])
        return table(number, title, ['Lĩnh vực', 'Số câu', 'Cosine', 'ROUGE-L', 'Token-F1'], rows,
                     notes, [source(folder / 'benchmark_report.json')])

    tables.append(system_table('23', 'Full System 722 câu — kết quả cập nhật kết hợp hai phương pháp', mixed,
        ['544 câu dùng CrossEncoder top-5; 178 câu dùng hợp RRF top-5 và CrossEncoder top-5 (Union). '
         'Subset chạy Union được chọn sau khi xem kết quả, nên đây là tổng hợp hậu kiểm, không phải một benchmark đồng nhất.',
         'Đáp án tham chiếu dùng goldfix696_v1: sửa reference câu 696, giữ các câu khác. '
         'Ba lượt Union chưa xong (520, 610, 634) dùng đáp án CrossEncoder đã hoàn tất; đủ 722 câu.',
         'Giữ nguyên Token-F1 gốc; không dùng phép chọn kết quả có Cosine cao nhất giữa hai phương pháp.'], MIXED))
    tables.append(system_table('23A', 'Đối chứng Full System 722 câu — CrossEncoder top-5', ce,
        ['Toàn bộ 722 câu dùng CrossEncoder top-5; đây là bản đối chiếu cho phương pháp chọn nguồn gốc.',
         'Dùng reference dataset gốc, bao gồm reference câu 696 trước sửa. '
         'Vì khác cả phương pháp lẫn reference so với Bảng 23, chênh lệch điểm không chỉ do Union.',
         'Cả hai bảng tổng hợp các phân vùng máy chạy/budget khác nhau; không phải phép đo một cấu hình budget/hardware đồng nhất.'], CE))
    return tables, protected, source_hashes, {
        'planner_samples': 1000, 'retrieval_samples': 200, 'system_samples': 722,
        'planner_native_score_matches_saved': True, 'planner_stored_rewrite_mean_verified': True,
        'retrieval_native_score_matches_saved': True, 'system_csv_means_match_saved_reports': True,
        'retrieval_checkpoint_active_steps': steps,
        'missing_measurements': ['rrf_recall@10', 'rrf_recall@20', 'rrf_recall@50'],
        'mixed_selection_method_counts': dict(method_counts),
        'api_calls': 0, 'model_inference': False, 'historical_artifacts_modified': False,
    }


def markdown(tables):
    text = ['# Kết quả thực nghiệm Planner, Retrieval và Full System', '',
            'Số liệu lấy từ các lần chạy Sonnet 5.5 đã lưu, kiểm tra lại offline. '
            'Điểm làm tròn 4 chữ số; phép tính dùng số đầy đủ. “Chưa đo” không phải 0.', '']
    for t in tables:
        text += [f'## Bảng {t["number"]}. {t["title"]}', '',
                 '| ' + ' | '.join(t['headers']) + ' |',
                 '| ' + ' | '.join('---' for _ in t['headers']) + ' |']
        text += ['| ' + ' | '.join(str(x) for x in row) + ' |' for row in t['rows']]
        text += ['', *[f'- {n}' for n in t['notes']], '',
                 'Nguồn: ' + ', '.join(f'`{s}`' for s in t['sources']), '']
    text += ['## Ghi chú sử dụng trong báo cáo', '',
             'LLM của các lượt chạy này là `claude-sonnet-5-5` qua API tương thích OpenAI của ShopAIKey. '
             'Đánh giá relevance của Retrieval dùng chính model này; Cosine/ROUGE-L/Token-F1 do code tính, không do Codex tự cho điểm.', '',
             'Các model local tại thời điểm thực nghiệm mang namespace nguồn; private mirrors minhquang24 '
             'được tạo sau đó và có weights/config/tokenizer khớp checksum. Không sửa lại lịch sử thực nghiệm theo tên repo mới.', '',
             'Phân bố Retrieval hiện tại: 40 câu/lĩnh vực, 100 có entities và 100 không entities; '
             'khác phân bố trong PDF gốc. Số liệu Bảng 23 không gán lại thành CrossEncoder thuần.', '']
    (OUT / 'TABLES_17_23.md').write_text('\n'.join(text), encoding='utf-8')


def word(tables):
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin = section.bottom_margin = Inches(0.85)
    section.left_margin = section.right_margin = Inches(0.9)
    for name in ('Normal', 'Title', 'Heading 1', 'Heading 2', 'Caption', 'Footer'):
        style = doc.styles[name]
        style.font.name = 'Times New Roman'
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'), 'Times New Roman')
        for font in style.element.xpath('./w:rPr/w:rFonts'):
            for attr in ('asciiTheme', 'hAnsiTheme', 'eastAsiaTheme', 'cstheme'):
                font.attrib.pop(qn('w:' + attr), None)
    normal = doc.styles['Normal']
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.1
    normal.paragraph_format.space_after = Pt(6)
    doc.styles['Title'].font.size = Pt(18)
    doc.styles['Heading 1'].font.size = Pt(15)
    for border in doc.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):
        border.set(qn('w:val'), 'nil')
    doc.core_properties.title = 'Kết quả thực nghiệm Planner, Retrieval và Full System'
    doc.core_properties.author = ''
    doc.core_properties.last_modified_by = ''
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run('Kết quả thực nghiệm Sonnet 5.5, trang ')
    field = OxmlElement('w:fldSimple')
    field.set(qn('w:instr'), 'PAGE')
    footer._p.append(field)
    footnotes = []

    def caption(text):
        p = doc.add_paragraph()
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(9)
        p.paragraph_format.space_after = Pt(5)
        r = p.add_run(text)
        r.bold = True
        r.font.size = Pt(11)
        return p

    def add_table(t, widths, note=True):
        p = caption(f'Bảng {t["number"]}. {t["title"]}')
        # A separate source footnote on each table makes the fragment reusable.
        marker = f'[[SRC{t["number"]}]]'
        p.add_run(marker)
        footnotes.append((marker, 'Nguồn: kết quả thực nghiệm đã lưu, ' + '; '.join(t['sources']) + '.'))
        tab = doc.add_table(rows=1, cols=len(t['headers']))
        tab.alignment = WD_TABLE_ALIGNMENT.CENTER
        tab.autofit = False
        for i, width in enumerate(widths):
            tab.columns[i].width = Inches(width)
        for i, label in enumerate(t['headers']):
            tab.rows[0].cells[i].text = label
        header = OxmlElement('w:tblHeader')
        tab.rows[0]._tr.get_or_add_trPr().append(header)
        for row in t['rows']:
            for cell, value in zip(tab.add_row().cells, row):
                cell.text = str(value)
        for ri, row in enumerate(tab.rows):
            cant = OxmlElement('w:cantSplit')
            row._tr.get_or_add_trPr().append(cant)
            for ci, cell in enumerate(row.cells):
                cell.width = Inches(widths[ci])
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                tcpr = cell._tc.get_or_add_tcPr()
                shade = OxmlElement('w:shd')
                shade.set(qn('w:fill'), 'E7E6E6' if ri == 0 else 'FFFFFF')
                tcpr.append(shade)
                borders = OxmlElement('w:tcBorders')
                for edge in ('top', 'left', 'bottom', 'right'):
                    elem = OxmlElement('w:' + edge)
                    for k, v in [('val', 'single'), ('sz', '4'), ('color', 'D9D9D9')]:
                        elem.set(qn('w:' + k), v)
                    borders.append(elem)
                tcpr.append(borders)
                for par in cell.paragraphs:
                    par.paragraph_format.space_after = Pt(3)
                    par.paragraph_format.space_before = Pt(3)
                    par.paragraph_format.line_spacing = 1.0
                    par.alignment = (WD_ALIGN_PARAGRAPH.LEFT if ci == 0 or t['number'] == '22'
                                     else WD_ALIGN_PARAGRAPH.RIGHT)
                    for run in par.runs:
                        run.font.name = 'Times New Roman'
                        run.font.size = Pt(10.5)
                        run.bold = ri == 0
        if note:
            for text in t['notes']:
                p = doc.add_paragraph(text)
                p.paragraph_format.space_after = Pt(4)
                for run in p.runs:
                    run.font.size = Pt(10)

    doc.add_paragraph('Kết quả thực nghiệm Sonnet 5.5', 'Title')
    doc.add_paragraph('Retrieval', 'Heading 1')
    doc.add_paragraph('Kết quả từ 200 câu đã hoàn tất; relevance top-5 được đánh giá bằng LLM-as-judge. '
                      'Điểm làm tròn 4 chữ số thập phân.')
    add_table(tables[0], [4.5, 2.2], note=False)
    add_table(tables[1], [2.5, 1.05, 1.05, 1.05, 1.05], note=False)
    add_table(tables[2], [2.5, 1.05, 1.05, 1.05, 1.05], note=False)
    doc.add_paragraph('Ghi chú: 40 câu/lĩnh vực, 100 có metadata/entities và 100 không có. '
                      'Judge max_tokens=512. Recall sau RRF chưa đo; checkpoint chỉ lưu top-5, '
                      'không đủ để tính lại top-10/20/50.', style='Normal')
    doc.add_page_break()
    doc.add_paragraph('Planner: phân loại và định tuyến', 'Heading 1')
    doc.add_paragraph('Bộ đánh giá gồm 1.000 câu, có cả trạng thái Web Search bật/tắt. '
                      'Precision, Recall và F1 được tính theo nhãn chính.')
    add_table(tables[3], [2.5, 1.05, 1.05, 1.05, 1.05])
    add_table(tables[4], [2.5, 1.05, 1.05, 1.05, 1.05])
    doc.add_page_break()
    doc.add_paragraph('Planner: thông tin trích xuất và vận hành', 'Heading 1')
    doc.add_paragraph('Bảng 22 tổng hợp cùng 1.000 đầu ra Planner đã lưu; '
                      'cosine rewrite được kiểm tra từ điểm từng mẫu, không gọi lại model.')
    add_table(tables[5], [1.7, 2.05, 2.95])
    doc.add_paragraph('Theo từng lĩnh vực: mỗi lĩnh vực có 144 mẫu legal, '
                      'routing accuracy 100%. Phép đo yêu cầu intent được chấp nhận và tool thuộc '
                      'tập công cụ hợp lệ; đây không phải phép phân loại tên lĩnh vực độc lập.')
    doc.add_page_break()
    doc.add_paragraph('Full System: kết quả 722 câu', 'Heading 1')
    doc.add_paragraph('Cosine similarity, ROUGE-L và Token-F1 được tính bằng code trên đáp án cuối '
                      'và đáp án tham chiếu. Token-F1 giữ implementation gốc.')
    add_table(tables[6], [2.5, 0.75, 1.15, 1.15, 1.15])
    add_table(tables[7], [2.5, 0.75, 1.15, 1.15, 1.15])
    doc.add_paragraph('Thông tin tái lập: model API claude-sonnet-5-5 qua ShopAIKey. '
                      'Các model local dùng checkpoint nguồn ở thời điểm chạy; private mirrors minhquang24 '
                      'được tạo sau đó và đã đối chiếu checksum. Không tái huấn luyện hay chạy lại '
                      'pipeline khi tổng hợp các bảng này.')
    path = OUT / 'TABLES_17_23.docx'
    doc.save(path)
    helper = native(SKILL / 'scripts/insert_note.py', 'insert_report_note')
    for i, (marker, note) in enumerate(footnotes):
        stage = OUT / f'.notes_{i}.docx'
        helper.insert_note(str(path), str(stage), 'footnote', marker, note)
        stage.replace(path)
    # Native footnotes created by helper inherit TNR from Normal; explicitly
    # set note styles as well for consistent Word/renderer layout.
    doc = Document(path)
    for style_name in ('Footnote Text', 'Footnote Reference'):
        if style_name in doc.styles:
            doc.styles[style_name].font.name = 'Times New Roman'
            if style_name == 'Footnote Text':
                doc.styles[style_name].font.size = Pt(8)
    doc.save(path)
    return path


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tables, protected, before, validation = data()
    markdown(tables)
    for t in tables:
        with (OUT / f'table_{t["number"]}.csv').open('w', encoding='utf-8-sig', newline='') as fobj:
            writer = csv.writer(fobj)
            writer.writerow(t['headers'])
            writer.writerows(t['rows'])
    (OUT / 'tables.json').write_text(json.dumps(tables, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    word(tables)
    after = {str(p.relative_to(ROOT)): sha(p) for p in protected}
    assert before == after
    validation['source_sha256'] = before
    validation['table_numbers'] = [t['number'] for t in tables]
    (OUT / 'validation.json').write_text(json.dumps(validation, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'tables': validation['table_numbers'], 'planner': 1000, 'retrieval': 200, 'system': 722,
                      'missing': validation['missing_measurements'], 'source_files_unchanged': True,
                      'output': str(OUT)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

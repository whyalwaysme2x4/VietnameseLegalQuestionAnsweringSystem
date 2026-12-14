"""Write native LaTeX tables from verified saved scores; zero model/API calls."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'codex_handoff/overleaf_report_vi'


def esc(text):
    replacements = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%',
                    '$': r'\$', '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}'}
    return ''.join(replacements.get(c, c) for c in str(text))


def main():
    tables = json.loads((ROOT / 'codex_handoff/report_tables_sonnet55/tables.json').read_text(encoding='utf-8'))
    tables = [t for t in tables if t['number'] != '23A']
    with (ROOT / 'runs/sonnet55_retrieval_rrf_recall_20261214/table17_completed.csv').open(
            encoding='utf-8-sig', newline='') as f:
        rrf = list(csv.DictReader(f))
    assert len(rrf) == 9 and len(tables) == 7
    names = {
        '17': ('Kết quả tổng thể của bộ truy xuất tích hợp.', 'retrieval-overall'),
        '18': ('Kết quả bộ truy xuất tích hợp theo lĩnh vực pháp luật (LLM-as-judge).', 'retrieval-domain'),
        '19': ('Kết quả bộ truy xuất tích hợp theo loại câu hỏi (LLM-as-judge).', 'retrieval-type'),
        '20': ('Kết quả phân loại ý định của Planner Agent.', 'planner-intent'),
        '21': ('Kết quả định tuyến công cụ của Planner Agent.', 'planner-tool'),
        '22': ('Trích xuất thực thể, hỏi làm rõ, viết lại truy vấn và độ ổn định vận hành của Planner Agent.', 'planner-other'),
        '23': ('Full System 722 câu — kết quả cập nhật kết hợp hai phương pháp', 'system-results'),
    }
    for t in tables:
        num = t['number']
        if num == '17':
            t['rows'] = [[r['metric'], f'{float(r["value"]):.4f}'] for r in rrf]
        title, label = names[num]
        if num == '22':
            # Keep data/definitions, concise and readable table cells.
            t['rows'][4][2] = 'Theo bộ đếm error/fallback của scorer gốc.'
        cols = 'p{3.3cm}p{4.2cm}X' if num == '22' else ('X' + 'r'*(len(t['headers'])-1))
        lines = [r'\begin{table}[htbp]\centering\small',
                 r'\caption{' + title + r'}\label{tab:' + label + '}',
                 r'\begin{tabularx}{\linewidth}{' + cols + '}', r'\toprule',
                 ' & '.join(esc(h) for h in t['headers']) + r'\\\midrule']
        for row in t['rows']:
            lines.append(' & '.join(esc(cell) for cell in row) + r'\\')
        lines += [r'\bottomrule', r'\end{tabularx}', r'\end{table}', '']
        (DEST / 'tables' / f'table_{num}.tex').write_text('\n'.join(lines), encoding='utf-8')
    (DEST / 'provenance/experimental_tables.json').write_text(
        json.dumps({'tables': [t['number'] for t in tables],
                    'rrf_source': 'runs/sonnet55_retrieval_rrf_recall_20261214/report.json',
                    'top5_and_planner_source': 'runs/sonnet55_original_full_20261213',
                    'system_source': 'runs/system_722_union178_goldfix696_20261214',
                    'system_methods': {'crossencoder_top5': 544, 'union_rrf5_cross5': 178},
                    'reference_version': 'goldfix696_v1',
                    'oracle_best_cosine_used': False}, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print('Wrote tables 17–23, no table 23A.')


if __name__ == '__main__':
    main()

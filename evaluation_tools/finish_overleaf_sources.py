"""Normalize prose spacing and flatten LaTeX inputs."""
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / 'codex_handoff/overleaf_report_vi'


def main():
    for p in [PROJECT / 'frontmatter.tex', *sorted((PROJECT / 'chapters').glob('*.tex'))]:
        text = p.read_text(encoding='utf-8')
        text = re.sub(r'(?<=\d)(?=(?:câu|mẫu|giây|giờ|phút|chiều|token|epoch|triệu|tham số|ứng viên|phần|chương|điều|GB|M tham số)\b)', ' ', text)
        text = re.sub(r'\b(đạt|bằng|từ|lên|trên|dưới|với|khoảng|gồm|là|và|có|tối đa|tổng thể|Accuracy|Recall|Precision|F1|ROUGE-L|Token-F1|Macro-F1|batch|gradient|warmup|hạng)(?=\d)', r'\1 ', text)
        text = re.sub(r'\b(Nghị định|Luật|năm|số|Mục|train/eval batch|weight decay|max grad norm)(?=\d)', r'\1 ', text)
        text = re.sub(r'\b(nhất|bình|cosine|bộ|score|Match|pool|entities|fallback|chia|nhật|lũy|vector|ra|cùng|lại|hợp|giờ|động|thường|hình|rồi|tới|benchmark|bố|trong|cuối|như|intent|tool|match|rõ|rate)(?=\d)', r'\1 ', text)
        text = re.sub(r'(?<=\d)(?=TB\b)', ' ', text)
        text = re.sub(r';(?=\d)', '; ', text)
        text = '\n'.join(line.replace('p{', 'L{').replace('X', 'Y')
                         if r'\begin{tabularx}' in line else line
                         for line in text.split('\n'))
        p.write_text(text, encoding='utf-8')
    for p in (PROJECT / 'tables').glob('*.tex'):
        text = p.read_text(encoding='utf-8')
        text = '\n'.join(line.replace('p{', 'L{').replace('X', 'Y')
                         if r'\begin{tabularx}' in line else line
                         for line in text.split('\n'))
        p.write_text(text, encoding='utf-8')

    def expand(path):
        text = path.read_text(encoding='utf-8')
        return re.sub(r'\\input\{([^}]+)\}', lambda m: '\n% BEGIN ' + m[1] + '\n' +
                      expand(PROJECT / (m[1] + '.tex')) + '\n% END ' + m[1] + '\n', text)

    flat = expand(PROJECT / 'main.tex')
    single = ROOT / 'codex_handoff/report_vi_single.tex'
    single.write_text(flat, encoding='utf-8')
    print(json.dumps({'flattened_tex': str(single), 'utf8_characters': len(flat),
                      'chapters': len(re.findall(r'\\chapter\{', flat)),
                      'tables': len(re.findall(r'\\begin\{table\}', flat)),
                      'equations': len(re.findall(r'\\begin\{equation\}', flat))}, indent=2))


if __name__ == '__main__':
    main()

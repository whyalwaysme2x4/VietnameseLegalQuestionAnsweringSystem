"""Read-only DOCX/corpus/index audit for System v2. No model or provider imports."""
from __future__ import annotations
import collections
import hashlib
import json
import re
import unicodedata
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs' / 'eval_system_v2_20261213'
DOMAINS = ['honNhan_GiaDinh', 'giaoThong_VanTai', 'giao_duc', 'laoDong_TienLuong', 'trachNhiem_HinhSu']
NS = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}

def sha(data):
    return hashlib.sha256(data).hexdigest()

def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFC', s).lower() if c.isalnum())

def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

def point_key(meta):
    return tuple(str(meta.get(k, '')) for k in ['STT', 'SoHieu', 'NgayBanHanh', 'Article', 'OriginalContent', 'SemanticChunk-Content'])

def read_index():
    points, offset = [], None
    while True:
        body = {'limit': 256, 'with_payload': True, 'with_vector': False}
        if offset is not None:
            body['offset'] = offset
        request = urllib.request.Request('http://127.0.0.1:6333/collections/Domain_Law/points/scroll',
            data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.load(response)['result']
        points.extend(result['points'])
        offset = result.get('next_page_offset')
        if offset is None:
            break
    return points

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    points = read_index()
    dump(OUT / 'qdrant_payloads.json', points)
    index = collections.defaultdict(list)
    for p in points:
        index[point_key(p['payload']['metadata'])].append(p['id'])
    manifests, summary = [], {}
    for domain in DOMAINS:
        folder = ROOT / 'dataset' / domain
        chunk_file = folder / f'handled_semantic_Chunk_content_{domain}_Extracted.json'
        article_file = folder / f'content_{domain}_Extracted.json'
        chunks = json.loads(chunk_file.read_text(encoding='utf-8'))
        article_rows = json.loads(article_file.read_text(encoding='utf-8'))
        docs = []
        for path in sorted(folder.glob('*.docx'), key=lambda x: int(x.stem)):
            with zipfile.ZipFile(path) as z:
                xml = z.read('word/document.xml')
                root = ET.fromstring(xml)
                paragraphs = [{'paragraph_index': i,
                    'text': ''.join(t.text or '' for t in p.findall('.//w:t', NS))}
                    for i, p in enumerate(root.findall('.//w:p', NS))]
                aux = []
                for name in z.namelist():
                    if re.fullmatch(r'word/(header\d+|footer\d+|footnotes|endnotes)\.xml', name):
                        ar = ET.fromstring(z.read(name))
                        aux.append({'part': name, 'text': '\n'.join(''.join(t.text or '' for t in p.findall('.//w:t', NS))
                            for p in ar.findall('.//w:p', NS))})
                figures = len(root.findall('.//w:drawing', NS))
                tracked = len(root.findall('.//w:ins', NS)) + len(root.findall('.//w:del', NS))
            body = '\n'.join(p['text'] for p in paragraphs)
            body_norm = norm(body)
            paragraph_norms = [(p['paragraph_index'], norm(p['text'])) for p in paragraphs]
            doc_chunks = [(i, c) for i, c in enumerate(chunks) if str(c['STT']) == path.stem]
            assert doc_chunks, path
            m = doc_chunks[0][1]
            doc = {'domain': domain, 'stt': path.stem, 'path': path.relative_to(ROOT).as_posix(),
                'sha256': sha(path.read_bytes()), 'document_number': m['SoHieu'], 'issued_date': m['NgayBanHanh'],
                'title': m['ChuDe'], 'paragraph_count': len(paragraphs), 'characters': len(body),
                'tables': len(root.findall('.//w:tbl', NS)), 'drawings': figures, 'tracked_changes': tracked,
                'legal_effect_status': 'not_independently_verified',
                'paragraphs': paragraphs, 'auxiliary_parts': aux, 'article_catalog': [], 'chunks': []}
            # Article boundaries: each source retains its full body order, including table paragraphs.
            headings = [(p['paragraph_index'], norm(p['text'])) for p in paragraphs
                if re.match(r'^\s*Điều\s+\d+', p['text'])]
            for i, c in doc_chunks:
                c = dict(c)
                c['source_id'] = f'{domain}:chunk:{i:05d}'
                c['chunk_row_index'] = i
                c['point_ids'] = index.get(point_key(c), [])
                c['original_content_sha256'] = sha(c['OriginalContent'].encode())
                art = norm(c['Article'] or '')
                starts = [j for j, h in headings if h == art]
                if not starts:
                    num = re.match(r'^Điều\s+(\d+[a-zđ]?)\.', c['Article'] or '')
                    if num:
                        starts = [j for j, h in headings if re.match(r'^\s*Điều\s+' + re.escape(num[1]) + r'\.', paragraphs[j]['text'])]
                ranges = []
                for start in starts:
                    stop = next((j for j, h in headings if j > start), len(paragraphs))
                    ranges.append([start, stop - 1])
                c['word_article_ranges'] = ranges
                chunk_norm = norm(c['OriginalContent'])
                c['word_exact_normalized_content_match'] = bool(chunk_norm and chunk_norm in body_norm)
                c['word_paragraph_matches'] = [j for j, text in paragraph_norms
                    if len(text) >= 35 and text in chunk_norm]
                doc['chunks'].append(c)
            for a in article_rows:
                if str(a['STT']) == path.stem:
                    doc['article_catalog'].append({'article': a['Article'], 'content': a['OriginalContent']})
            docs.append(doc)
            manifests.append({k: v for k, v in doc.items() if k not in ['paragraphs', 'auxiliary_parts', 'article_catalog', 'chunks']})
            dump(OUT / 'word_sources' / domain / f'{path.stem}.json', doc)
        dump(OUT / f'{domain}_catalog.json', [{k: v for k, v in d.items() if k not in ['paragraphs', 'auxiliary_parts', 'chunks']} for d in docs])
        summary[domain] = {'word_files': len(docs), 'chunks': len(chunks),
            'chunks_mapped_to_index': sum(bool(c['point_ids']) for d in docs for c in d['chunks']),
            'chunks_with_word_normalized_match': sum(c['word_exact_normalized_content_match'] for d in docs for c in d['chunks']),
            'characters_read': sum(d['characters'] for d in docs),
            'tracked_changes': sum(d['tracked_changes'] for d in docs)}
        print(domain, summary[domain], flush=True)
    dump(OUT / 'word_manifest.json', manifests)
    dump(OUT / 'corpus_audit.json', {'qdrant_points': len(points), 'domains': summary,
        'method': 'Every DOCX body paragraph/table read; metadata/article/handled chunk crosswalk. Legal effectiveness not verified.'})

if __name__ == '__main__':
    main()

"""Build a deterministic authoring queue from Word-verified, indexed passages."""
from __future__ import annotations
import json
import re
from pathlib import Path
from build_system_v2_corpus import ROOT, OUT, DOMAINS, norm, dump, sha

def units_for_doc(doc):
    units = []
    paragraph_norms = [(p, norm(p['text'])) for p in doc['paragraphs']]
    chunk_norms = {c['source_id']: norm(c['OriginalContent']) for c in doc['chunks']}
    for article in doc['article_catalog']:
        title = article['article'] or ''
        if doc['domain'] == 'honNhan_GiaDinh' and doc['stt'] in ['3', '6']:
            if not re.search(r'bạo lực gia đình|thành viên gia đình|chăm sóc|hôn nhân|kết hôn|tảo hôn|nuôi con nuôi|mang thai hộ|cấp dưỡng', title, re.I):
                continue
        if re.search(r'Phạm vi|Đối tượng áp dụng|Hiệu lực|Trách nhiệm thi hành|Điều khoản thi hành|Tổ chức thực hiện|Điều khoản chuyển tiếp|bãi bỏ', title, re.I):
            continue
        chunks = [c for c in doc['chunks'] if c['Article'] == title and c['point_ids']]
        if not chunks:
            continue
        content = article['content'] or ''
        # A whole numbered clause, including its following lettered subparagraphs.
        parts = re.split(r'(?m)(?=^\s*\d+\.\s)', content)
        if len(parts) == 1:
            parts = [content]
        options = []
        for part in parts:
            part = part.strip()
            if part.endswith(':'):
                continue  # A lead-in alone is not a complete answer/evidence passage.
            if not (100 <= len(part) <= 1500) or re.search(r'\(được bãi bỏ\)|^Căn cứ ', part):
                continue
            n = norm(part)
            matches = [c for c in chunks if n in chunk_norms[c['source_id']]]
            if not matches:
                continue
            c = matches[0]
            paras = doc['paragraphs']
            relevant = [p for p,pn in paragraph_norms if len(pn) >= 25 and pn in n]
            # Require literal, ordered Word evidence; no handled-only unsupported answers.
            ranges = c['word_article_ranges']
            relevant = [p for p in relevant if any(a <= p['paragraph_index'] <= b for a,b in ranges)]
            joined = norm('\n'.join(p['text'] for p in relevant))
            if n != joined:
                continue
            options.append({'article': title, 'text': part, 'source_id': c['source_id'],
                'point_ids': c['point_ids'], 'word_paragraph_indices': [p['paragraph_index'] for p in relevant],
                'passage_sha256': sha(part.encode('utf-8'))})
        if options:
            # Prefer shorter complete clauses; keep remaining ones for contextual review.
            options.sort(key=lambda p: (len(p['text']) > 850, int(re.match(r'^(\d+)\.', p['text'])[1]) if re.match(r'^(\d+)\.', p['text']) else 0))
            units.append({'article': title, 'primary': options[0], 'alternatives': options[1:]})
    return units

def main():
    all_queues = {}
    for domain in DOMAINS:
        docs = [json.loads(p.read_text(encoding='utf-8')) for p in sorted((OUT/'word_sources'/domain).glob('*.json'), key=lambda p: int(p.stem))]
        inventory = {}
        for d in docs:
            inventory[int(d['stt'])] = {'doc': d, 'units': units_for_doc(d)}
        dump(OUT / 'authoring' / f'{domain}_available.json', {str(k): {'number':v['doc']['document_number'], 'title':v['doc']['title'], 'units':v['units']} for k,v in inventory.items()})
        queue, used = [], {}
        def add(docnum, kind, multi=False):
            obj = inventory[docnum]
            units = obj['units']
            if not units:
                raise ValueError((domain, docnum, 'no verified passage'))
            pos = used.get(docnum, 0)
            if multi:
                if len(units) < 2:
                    # Shift multis to the principal, longer legal documents.
                    docnum = max(inventory, key=lambda k: len(inventory[k]['units']))
                    obj = inventory[docnum]; units = obj['units']; pos = used.get(docnum, 0)
                a = units[pos % len(units)]['primary']
                b = units[(pos+1) % len(units)]['primary']
                passages = [a, b]
                used[docnum] = pos + 2
            else:
                unit = units[pos % len(units)]
                cycle = pos // len(units)
                alternatives = [unit['primary']] + unit['alternatives']
                passages = [alternatives[min(cycle, len(alternatives)-1)]]
                used[docnum] = pos + 1
            queue.append({'slot': len(queue)+1, 'type':kind, 'doc':docnum,
                'document_number':obj['doc']['document_number'], 'document_title':obj['doc']['title'],
                'passages':passages})
        n = len(docs)
        for i in range(40):
            add(1 + i % n, 'direct')
        for i in range(24):
            add((41+i if 41+i <= n else 1+(i-max(0,n-40)) % n) if n>40 else 1+i%n, 'situational')
        for i in range(16):
            add(1+(i+24)%n, 'multi_source', True)
        all_queues[domain] = queue
        dump(OUT / 'authoring' / f'{domain}_queue.json', queue)
        print(domain, 'verified articles',sum(len(v['units']) for v in inventory.values()), 'QA slots',len(queue),
            'document coverage',len(set(q['doc'] for q in queue)), flush=True)
    dump(OUT / 'authoring' / 'queue.json', all_queues)

if __name__ == '__main__':
    main()

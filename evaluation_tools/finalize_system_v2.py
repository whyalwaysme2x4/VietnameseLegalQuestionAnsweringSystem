"""Assemble authored QAs; validate Word + handled JSON + frozen live-index evidence.

This module has no model/provider imports and never runs the benchmark.
"""
from __future__ import annotations
import collections
import functools
import csv
import io
import json
import re
import unicodedata
from pathlib import Path
from build_system_v2_corpus import ROOT, OUT, DOMAINS, norm, dump, sha

DEST = ROOT / 'source_research' / 'Eval_System' / 'v2'
PREFIXES = dict(zip(DOMAINS, ['HN', 'GT', 'GD', 'LD', 'HS']))
LABELS = dict(zip(DOMAINS, ['Hôn nhân và Gia đình', 'Giao thông vận tải', 'Giáo dục', 'Lao động và Tiền lương', 'Trách nhiệm hình sự']))
FIELDS = ['sample_id', 'domain', 'question_type', 'question', 'reference_answer', 'answer', 'gold_sources']
RESULT_FIELDS = ['sample_id','domain','question_type','question','reference_answer','sample_answer',
    'system_response','system_answer','status','error_type','plan_intent','plan_tool','n_references',
    'citations_json','latency_ms','run_id','provider','model','cosine','rouge_l','token_f1']

@functools.lru_cache(maxsize=160)
def load_doc(domain, stt):
    return json.loads((OUT/'word_sources'/domain/(str(stt)+'.json')).read_text(encoding='utf-8'))

def csv_bytes(rows, fields):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: (json.dumps(row[k], ensure_ascii=False, separators=(',',':')) if isinstance(row.get(k), (dict,list)) else row.get(k,'')) for k in fields})
    return stream.getvalue().encode('utf-8-sig')

def resolve_overrides(domain, queue, overrides):
    available = json.loads((OUT / 'authoring' / f'{domain}_available.json').read_text(encoding='utf-8'))
    for slot, refs in overrides.get(domain, {}).items():
        target = queue[int(slot)-1]
        resolved = []
        for ref in refs:
            doc = available[str(ref['doc'])]
            unit = next(u for u in doc['units'] if u['article'].startswith(f"Điều {ref['article_number']}."))
            options = [unit['primary']] + unit['alternatives']
            passage = next(p for p in options if (int(re.match(r'^(\d+)\.',p['text'])[1]) if re.match(r'^(\d+)\.',p['text']) else 0) == ref['clause'])
            resolved.append(passage)
        target['passages'] = resolved
        target['source_selection_override'] = refs
    return queue

def validate_rows(rows):
    if len(rows) != 400 or len({r['sample_id'] for r in rows}) != 400:
        raise ValueError('Expected exactly 400 unique sample IDs')
    counts = {d: collections.Counter(r['question_type'] for r in rows if r['domain']==d) for d in DOMAINS}
    if any(c != {'direct':40,'situational':24,'multi_source':16} for c in counts.values()):
        raise ValueError(f'Incorrect domain/type quotas: {counts}')
    questions = [norm(r['question']) for r in rows]
    if len(set(questions)) != 400:
        raise ValueError('Duplicate normalized question')
    for r in rows:
        if not r['question'].strip() or not r['reference_answer'].strip() or r['answer'] != r['reference_answer']:
            raise ValueError(('Empty/mismatched QA',r['sample_id']))
        if r['question_type'] == 'multi_source' and len(r['gold_sources']) < 2:
            raise ValueError(('Missing multi-passage gold',r['sample_id']))
        if r['question_type'] == 'multi_source' and len({s['source_id'] for s in r['gold_sources']}) < 2:
            raise ValueError(('Multi-source requires distinct indexed chunks',r['sample_id']))
        for s in r['gold_sources']:
            path = ROOT / s['word_file']
            if sha(path.read_bytes()) != s['word_sha256']:
                raise ValueError(('Word hash mismatch',r['sample_id']))
            doc = load_doc(s['domain'],s['word_stt'])
            c = next(c for c in doc['chunks'] if c['source_id'] == s['source_id'])
            actual = '\n'.join(doc['paragraphs'][i]['text'] for i in s['word_paragraph_indices'])
            if norm(actual) != norm(s['evidence_text']) or norm(s['evidence_text']) not in norm(c['OriginalContent']):
                raise ValueError(('Untraceable Word/handled evidence',r['sample_id']))
            if not s['qdrant_point_ids'] or any(p not in c['point_ids'] for p in s['qdrant_point_ids']):
                raise ValueError(('Unknown indexed point',r['sample_id']))
            if sha(s['evidence_text'].encode()) != s['evidence_sha256']:
                raise ValueError(('Evidence hash mismatch',r['sample_id']))
    return {d:dict(c) for d,c in counts.items()}

def main():
    overrides = json.loads((OUT/'authoring/source_overrides.json').read_text(encoding='utf-8'))
    sources_by_id = {}
    for domain in DOMAINS:
        for path in (OUT/'word_sources'/domain).glob('*.json'):
            doc = load_doc(domain,path.stem)
            sources_by_id.update({c['source_id']:(doc,c) for c in doc['chunks']})
    rows = []
    selections = {}
    for domain in DOMAINS:
        queue = json.loads((OUT/'authoring'/f'{domain}_queue.json').read_text(encoding='utf-8'))
        queue = resolve_overrides(domain, queue, overrides)
        authored = {}
        for line in (OUT/'authoring'/f'{domain}_qa.txt').read_text(encoding='utf-8').splitlines():
            if line.strip():
                slot, question, answer = line.split('|',2)
                if int(slot) in authored:
                    raise ValueError(('Duplicate authored slot',domain,slot))
                authored[int(slot)] = (question, answer)
        if set(authored) != set(range(1,81)):
            raise ValueError(('Missing authored slots',domain))
        for item in queue:
            question, answer = authored[item['slot']]
            sources = []
            for p in item['passages']:
                source_domain, _, chunk_index = p['source_id'].split(':')
                found = sources_by_id.get(p['source_id'])
                if found is None:
                    raise ValueError(p['source_id'])
                doc,c = found
                sources.append({'source_id': p['source_id'], 'domain': source_domain,
                    'word_file': doc['path'], 'word_stt': doc['stt'], 'word_sha256':doc['sha256'],
                    'word_paragraph_indices':p['word_paragraph_indices'],
                    'document_number':c['SoHieu'],'issued_date':c['NgayBanHanh'], 'document_title':c['ChuDe'],
                    'article':p['article'], 'clause':re.match(r'^(\d+)\.',p['text'])[1] if re.match(r'^(\d+)\.',p['text']) else None,
                    'evidence_text':p['text'], 'evidence_sha256':p['passage_sha256'],
                    'chunk_row_index':c['chunk_row_index'], 'original_chunk_sha256':c['original_content_sha256'],
                    'qdrant_collection':'Domain_Law','qdrant_point_ids':p['point_ids'],
                    'legal_effect_status':'not_independently_verified'})
            rows.append({'sample_id':f"EVAL2-{PREFIXES[domain]}-{item['slot']:03d}",
                'domain':domain,'question_type':item['type'],'question':question,'reference_answer':answer,
                'answer':answer,'gold_sources':sources,
                'authoring_method':'Codex authored from Word-verified corpus evidence; reference fixed before System v2 run',
                'review_status':'source_reviewed_by_author; independent_legal_expert_review_pending',
                'evaluation_scope':'frozen_corpus_version; not an assertion of currently effective law'})
        selections[domain] = queue
    quotas = validate_rows(rows)
    DEST.mkdir(parents=True,exist_ok=True)
    dataset_csv = csv_bytes(rows,FIELDS)
    dataset_jsonl = ''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows).encode()
    (DEST/'eval_system_v2.csv').write_bytes(dataset_csv)
    # Native runner uses csv.DictReader(encoding='utf-8'), so its 3-column input has no BOM.
    (DEST/'eval_system_v2_native.csv').write_bytes(csv_bytes(rows,['domain','question','answer']).decode('utf-8-sig').encode('utf-8'))
    (DEST/'eval_system_v2.jsonl').write_bytes(dataset_jsonl)
    by_domain = DEST/'by_domain'; by_domain.mkdir(exist_ok=True)
    for domain in DOMAINS:
        (by_domain/f'{domain}.csv').write_bytes(csv_bytes([r for r in rows if r['domain']==domain],FIELDS))
    template = [{**{k:r[k] for k in ['sample_id','domain','question_type','question','reference_answer']},
        'sample_answer':r['reference_answer'],'status':'not_run','citations_json':'[]'} for r in rows]
    (DEST/'system_results_template.csv').write_bytes(csv_bytes(template,RESULT_FIELDS))
    word_manifest = json.loads((OUT/'word_manifest.json').read_text(encoding='utf-8'))
    for w in word_manifest:
        related = [r['sample_id'] for r in rows if any(s['word_file']==w['path'] for s in r['gold_sources'])]
        w['qa_ids'] = related
        w['qa_count'] = len(related)
        w['review_status'] = 'full_body_extracted; article_catalog_scanned; selected_evidence_read_for_QA; current_effect_unverified'
    if any(w['qa_count']==0 for w in word_manifest):
        raise ValueError('A Word file has no authored QA coverage')
    dump(DEST/'word_review_manifest.json',word_manifest)
    dump(OUT/'authoring/final_source_selections.json',selections)
    evidence_groups = collections.defaultdict(list)
    for r in rows:
        sig = tuple(sorted(s['evidence_sha256'] for s in r['gold_sources']))
        evidence_groups[sig].append(r['sample_id'])
    repeats = [ids for ids in evidence_groups.values() if len(ids)>1]
    old_files = [ROOT/'source_research/Eval_System/eval_system_dataset.csv',ROOT/'source_research/Eval_Retrieval/eval_retrieval_dataset.csv']
    overlap = {}
    for path in old_files:
        if path.exists():
            with path.open(encoding='utf-8-sig',newline='') as stream:
                old = list(csv.DictReader(stream))
            oldq = {norm(r.get('question',r.get('query',''))) for r in old}
            overlap[path.relative_to(ROOT).as_posix()] = [r['sample_id'] for r in rows if norm(r['question']) in oldq]
    retrieval_path = ROOT/'source_research/Eval_Retrieval/retrieval_eval_dataset.json'
    oldq = {norm(r['query']) for r in json.loads(retrieval_path.read_text(encoding='utf-8'))}
    overlap[retrieval_path.relative_to(ROOT).as_posix()] = [r['sample_id'] for r in rows if norm(r['question']) in oldq]
    receipt = {'n_total':len(rows),'quotas':quotas,'word_files_read':len(word_manifest),
        'word_files_represented':sum(bool(w['qa_count']) for w in word_manifest),'gold_passages':sum(len(r['gold_sources']) for r in rows),
        'unique_gold_point_ids':len({p for r in rows for s in r['gold_sources'] for p in s['qdrant_point_ids']}),
        'all_sources_word_and_index_verified':True,'exact_normalized_question_overlap_with_old':overlap,
        'identical_evidence_set_groups':repeats,
        'note':'Related questions may share evidence; this is not 400 statistically independent legal facts. No System/LLM inference was used to select references.',
        'api_calls':0,'metrics_computed':False,'independent_legal_expert_review':False}
    dump(DEST/'validation_receipt.json',receipt)
    files = [p for p in DEST.rglob('*') if p.is_file() and p.name!='freeze_manifest.json']
    freeze = {'benchmark':'eval_system_v2','version':'2.0.0','created_local_date':'2026-12-13',
        'scope':'original five-domain corpus; supersedes historical two-domain handoff for this task',
        'n_total':400,'quotas':quotas,'token_f1':'original set-intersection implementation; unchanged by user instruction',
        'rouge_l':'native rouge-score use_stemmer=True; unchanged',
        'cosine':'native minhquang24/embedding_finetuned; unchanged',
        'native_eval_sha256':sha((ROOT/'source_research/Eval_System/eval_system.py').read_bytes()),
        'corpus_audit_sha256':sha((OUT/'corpus_audit.json').read_bytes()),
        'qdrant_payload_export_sha256':sha((OUT/'qdrant_payloads.json').read_bytes()),
        'files':{p.relative_to(DEST).as_posix():sha(p.read_bytes()) for p in files}}
    dump(DEST/'freeze_manifest.json',freeze)
    print(json.dumps({k:v for k,v in receipt.items() if k not in ['identical_evidence_set_groups','note']},ensure_ascii=False,indent=2))
    print('shared evidence groups:',len(repeats))

if __name__=='__main__':
    main()

"""Read-only checkpoint diagnosis; no model imports, inference or network."""
import csv
import ast
import contextlib
import hashlib
import io
import json
import re
import sqlite3
import textwrap
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'runs/system_722_crossencoder_complete_20261214_190317'
OUT = BASE / 'cosine_below_0_5_diagnosis'
tree = ast.parse((ROOT/'source/function/utils_shared.py').read_text(encoding='utf-8-sig'))
functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('clean_code_fence_safe','parse_raw_json')]
namespace = {'json':json, 're':re, 'textwrap':textwrap}
exec(compile(ast.fix_missing_locations(ast.Module(body=functions,type_ignores=[])), 'native_parser_ast', 'exec'), namespace)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def unpack(value):
    kind = value['type']
    if kind == 'dict':
        return {unpack(k): unpack(v) for k, v in value['items']}
    if kind in ('list', 'tuple'):
        return [unpack(v) for v in value['items']]
    return value['value']


def parse(text):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return namespace['parse_raw_json'](namespace['clean_code_fence_safe'](text))
    except (ValueError, TypeError):
        return None


def embedded_object(text):
    # Diagnosis only: distinguish actual refusal from a useful answer lost by
    # formatting. This never replaces the native parser or benchmark answer.
    for match in re.finditer(r'\{', text):
        try:
            value,_ = json.JSONDecoder().raw_decode(text[match.start():])
            if isinstance(value,dict) and 'answer' in value:
                return value
        except ValueError:
            pass
    return None


def norm(text):
    text = text.replace('_', ' ')
    for char in '.,!?:;':
        text = text.replace(' ' + char, char)
    return ' '.join(text.split())


def category(row):
    answer = row['system_answer']
    if answer.startswith('Xin lỗi bạn, thông tin này không có trong cơ sở tri thức'):
        return 'no_citation_fallback'
    if 'Kiến thức này nằm ngoài phạm vi hiểu biết' in answer:
        return 'generator_refusal_with_citations'
    if 'không tìm thấy quy định cụ thể' in answer:
        return 'partial_insufficient_information'
    return 'substantive_answer'


def pool_for(run, key, ordinal, cross, old_case):
    candidates = [run/'retrieval_pools'/key[:6]/f'ordinal_{ordinal}.json']
    imported = Path('C:/Users/Admin/Downloads/LegalQA_Part2_223_472_Results/versions/02_crossencoder_budget_retry/diagnostics/rrf_pools')
    if 223 <= int(key[:6])+1 <= 472 and imported.exists():
        candidates += sorted(imported.glob(f'{key[:6]}_{ordinal}_*.json'))
    for path in candidates:
        if not path.exists():
            continue
        value = read(path)
        if value.get('sample') and value['sample'] != key:
            continue
        pool = value.get('rrf_pool', value.get('pool'))
        if pool is not None and all(any(norm(t)==norm(p[0]) for p in pool) for t,_ in cross):
            return pool, str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    if old_case:
        for rnd in old_case.get('rounds', []):
            if rnd['end_ordinal'] == ordinal and rnd['cross_top5'] == cross:
                return rnd['rrf_pool'], 'rerank_diagnosis_130/completed_cases.json (exact cross-step match)'
    return None, None


def main():
    OUT.mkdir(exist_ok=True)
    source = BASE/'crossencoder_722_scored.csv'
    rows = list(csv.DictReader(source.open(encoding='utf-8-sig', newline='')))
    assert len(rows)==722 and len({r['sample_key'] for r in rows})==722
    low = [r for r in rows if float(r['cosine']) < .5]
    previous = ROOT/'runs/sonnet55_laptop_part3_250_20261214/rerank_diagnosis_130/completed_cases.json'
    old_cases = {c['position']:c for c in read(previous)}
    parts = read(BASE/'source_manifest.json')['parts']
    dbs = {}
    for part in parts:
        path = ROOT/part['checkpoint']
        conn = sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)
        conn.row_factory = sqlite3.Row
        dbs[str(part['part'])] = (conn, path.parent.parent)
    cases = []
    for row in low:
        key = row['sample_key']; position = int(row['position'])
        db, run = dbs[row['part']]
        saved = db.execute('select completed,value from samples where key=?',(key,)).fetchone()
        assert saved['completed'] and json.loads(saved['value'])['system_answer']==row['system_answer']
        frames = [dict(e) for e in db.execute('select * from events where sample=? order by id',(key,))]
        finals = [f for f in frames if (p:=json.loads(f['payload'])).get('type')=='final' and p.get('answer')==row['system_answer']]
        assert finals, position
        attempt = finals[-1]['attempt']
        events = [json.loads(f['payload']) for f in frames if f['attempt']==attempt]
        calls = [dict(c) for c in db.execute('select ordinal,response from calls where sample=? and active=1 order by ordinal,id',(key,))]
        parsed = [{'ordinal':c['ordinal'],'parsed':parse(c['response'])} for c in calls]
        generators = []
        for raw, value in zip(calls,parsed):
            agent_fields = {'tool','intent','rewritten_query','relevance_score','decision','is_grounded','unsupported_claims'}
            if isinstance(value['parsed'],dict) and not agent_fields.intersection(value['parsed']) and ('"answer"' in raw['response'] or '"key"' in raw['response']):
                generators.append({**value,'native_parse_ok':True})
            elif (embedded:=embedded_object(raw['response'])) is not None:
                generators.append({'ordinal':raw['ordinal'],'parsed':embedded,'native_parse_ok':False,'diagnostic_embedded_object_only':True})
        if category(row)=='no_citation_fallback' and not generators:
            generators.append({'ordinal':calls[-1]['ordinal'],'parsed':{'answer':calls[-1]['response'],'key':None},
                               'native_parse_ok':False,'diagnostic_plain_text_only':True})
        steps = [dict(s) for s in db.execute('select * from steps where sample=? and active=1 order by ordinal,id',(key,))]
        retrieval = [s for s in steps if s['name']=='rag_retrieve_rerank']
        extracts = {s['ordinal']:unpack(json.loads(s['value'])) for s in steps if s['name']=='bert_extract'}
        grades = [e for e in events if e.get('type')=='grade']
        queries = [e for e in events if e.get('type')=='retrieve_start']
        rounds=[]
        for idx, step in enumerate(retrieval):
            cross = unpack(json.loads(step['value']))
            pool, pool_path = pool_for(run,key,step['end_ordinal'],cross,old_cases.get(position))
            docs=[]
            for rank,(text,info) in enumerate(cross,1):
                md = info.get('doc_metadata',{})
                docs.append({'rank_cross':rank,'rank_rrf': next((i+1 for i,p in enumerate(pool) if norm(p[0])==norm(text)),None) if pool else None,
                             'article':md.get('Article'),'document':md.get('SoHieu'),'score':info.get('score'),
                             'content':text,'bert_snippet':extracts.get(step['end_ordinal'],{}).get(rank-1)})
            rounds.append({'iteration':idx+1,'query':queries[idx].get('query') if idx<len(queries) else None,
                           'grade':grades[idx] if idx<len(grades) else None,'docs':docs,'pool':pool,'pool_path':pool_path})
        best = max(range(len(grades)),key=lambda i:grades[i]['relevance_score'])+1 if grades else None
        raw_keys = [c['parsed'].get('key') for c in generators]
        cases.append({**row,'position':position,'cosine':float(row['cosine']),'category':category(row),'trace_attempt':attempt,
                      'checkpoint':str(run/'checkpoints'/f'system_part{row["part"]}.sqlite3'),
                      'events':events,'calls':calls,'generators':generators,'raw_generator_keys':raw_keys,
                      'selected_iteration_by_native_strict_gt':best,'rounds':rounds})
    for db,_ in dbs.values():
        db.close()
    summary={'source':str(source.relative_to(ROOT)),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
             'n_total':722,'threshold':.5,'n_below':len(cases),'category_counts':dict(Counter(c['category'] for c in cases)),
             'by_domain':dict(Counter(c['domain'] for c in cases)),
             'no_reference_count':sum(int(c['n_references'])==0 for c in cases),
             'fallback_native_valid_empty_keys':sum(c['category']=='no_citation_fallback' and c['generators'][-1]['native_parse_ok'] and c['raw_generator_keys'][-1]==[] for c in cases),
             'fallback_malformed_embedded_empty_keys':sum(c['category']=='no_citation_fallback' and not c['generators'][-1]['native_parse_ok'] and c['raw_generator_keys'][-1]==[] for c in cases),
             'fallback_plain_text_refusal_positions':[c['position'] for c in cases if c['category']=='no_citation_fallback' and c['generators'][-1].get('diagnostic_plain_text_only')],
             'fallback_native_generator_parse_failure_positions':[c['position'] for c in cases if c['category']=='no_citation_fallback' and c['generators'] and not c['generators'][-1]['native_parse_ok']],
             'no_citation_fallback_contains_checker_event':sum(any(e.get('type')=='check' for e in c['events']) for c in cases if c['category']=='no_citation_fallback'),
             'at_least_one_rrf_pool_available':sum(any(r['pool'] is not None for r in c['rounds']) for c in cases),
             'negative_positions':[c['position'] for c in cases if c['cosine']<0],
             'api_calls_during_audit':0,'model_inference_during_audit':0,'checkpoint_connections':'read-only',
             'score_or_pipeline_changed':False}
    (OUT/'cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    reviews = read(OUT/'reviewed_findings.json') if (OUT/'reviewed_findings.json').exists() else {}
    labels = {'no_citation_fallback':'Không citation → fallback',
              'generator_refusal_with_citations':'Từ chối nhưng có citation',
              'partial_insufficient_information':'Trả lời thiếu nội dung',
              'substantive_answer':'Có nội dung; cần đối chiếu gold/căn cứ'}
    for case in cases:
        case['review_note'] = reviews.get(str(case['position']),
            'ĐÃ XÁC NHẬN triệu chứng theo output/trace. CHƯA KHÓA nguyên nhân: cần gold-source đối chiếu đúng chunk trong pool và top-5; không suy ra toàn corpus thiếu nguồn.')
    fields=['position','cosine','category','n_references','domain','question','answer','system_answer','review_note']
    with (OUT/'low_cosine_cases.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(cases)
    md=['# Danh sách 157 câu Cosine < 0,5 và chẩn đoán', '',
        'Baseline CrossEncoder top-5, dataset gốc. Đọc checkpoint SQLite ở chế độ chỉ đọc; không gọi API, không load model, không sửa điểm/gold/pipeline. Số câu là vị trí 1-based trong dataset.', '',
        f'Các nhóm triệu chứng không đồng nghĩa đã khóa root cause cho mọi câu. Có ít nhất một pool RRF đối chiếu được ở 115/157 câu; 42 câu còn lại chưa đủ pool lưu để kết luận nguồn bị mất trước hay sau rerank. Có {len(reviews)} ghi chú đối chiếu sâu; các câu khác giữ trạng thái chưa khóa nguyên nhân.', '',
        '| Câu | Cosine | Triệu chứng | Câu hỏi | Bằng chứng / giới hạn |',
        '|---:|---:|---|---|---|']
    def cell(value):
        return ' '.join(str(value).split()).replace('|','\\|')
    for case in cases:
        md.append(f"| {case['position']} | {case['cosine']:.6f} | {labels[case['category']]} | {cell(case['question'])} | {cell(case['review_note'])} |")
    (OUT/'QUESTIONS.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    main()

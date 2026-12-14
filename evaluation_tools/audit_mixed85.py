"""Offline trace inventory for the CURRENT mixed722 cases with Cosine < .5."""
import contextlib
import csv
import json
from pathlib import Path
import sqlite3

from evaluation_tools.audit_low_cosine_722 import parse,embedded_object,norm,unpack,category

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'runs/system_722_updated_union168_20261214'
OUT=BASE/'cause_audit_85'


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    rows=list(csv.DictReader((BASE/'cosine_below_0_5.csv').open(encoding='utf-8-sig',newline='')))
    old={c['position']:c for c in read(ROOT/'runs/system_722_crossencoder_complete_20261214_190317/cosine_below_0_5_diagnosis/cases.json')}
    cases=[]
    for row in rows:
        n=int(row['position']);key=row['sample_key']
        if row['selection_method']=='crossencoder_top5':
            saved=old[n]
            assert saved['system_answer']==row['system_answer'] and saved['sample_key']==key
            assert abs(float(saved['cosine'])-float(row['cosine']))<1e-12
            cases.append({**saved,**row,'position':n,'cosine':float(row['cosine'])})
            continue
        folder=(ROOT/row['source_result_file']).parent
        dbpath=folder/'cases'/f'question_{n}'/'checkpoints/system.sqlite3'
        with contextlib.closing(sqlite3.connect(dbpath.resolve().as_uri()+'?mode=ro',uri=True)) as db:
            db.row_factory=sqlite3.Row
            value=db.execute('select value from samples where key=? and completed=1',(key,)).fetchone()
            assert value and json.loads(value['value'])['system_answer']==row['system_answer']
            frames=[dict(x) for x in db.execute('select * from events where sample=? order by id',(key,))]
            finals=[f for f in frames if (p:=json.loads(f['payload'])).get('type')=='final' and p.get('answer')==row['system_answer']]
            assert finals
            attempt=finals[-1]['attempt'];events=[json.loads(f['payload']) for f in frames if f['attempt']==attempt]
            calls=[dict(c) for c in db.execute('select ordinal,response from calls where sample=? and active=1 order by ordinal,id',(key,))]
            steps=[dict(s) for s in db.execute('select * from steps where sample=? and active=1 order by ordinal,id',(key,))]
        generators=[]
        for raw in calls:
            p=parse(raw['response']);agent_fields={'tool','intent','rewritten_query','relevance_score','decision','is_grounded','unsupported_claims'}
            if isinstance(p,dict) and not agent_fields.intersection(p) and ('"answer"' in raw['response'] or '"key"' in raw['response']):
                generators.append({'ordinal':raw['ordinal'],'parsed':p,'native_parse_ok':True})
            elif (p:=embedded_object(raw['response'])) is not None:
                generators.append({'ordinal':raw['ordinal'],'parsed':p,'native_parse_ok':False})
        if category(row)=='no_citation_fallback' and not generators:
            generators=[{'ordinal':calls[-1]['ordinal'],'parsed':{'answer':calls[-1]['response'],'key':None},'native_parse_ok':False}]
        extracts={s['ordinal']:unpack(json.loads(s['value'])) for s in steps if s['name']=='bert_extract'}
        queries=[e for e in events if e.get('type')=='retrieve_start'];grades=[e for e in events if e.get('type')=='grade']
        rounds=[]
        for i,s in enumerate(x for x in steps if x['name']=='rag_retrieve_rerank'):
            selected=unpack(json.loads(s['value']))
            receipt_path=folder/'selection_receipts'/key[:6]/f'ordinal_{s["end_ordinal"]}.json'
            receipt=read(receipt_path) if receipt_path.exists() else None
            if receipt:assert receipt['selected']==selected
            pool=receipt['rrf_pool'] if receipt else None
            docs=[]
            for rank,(text,info) in enumerate(selected,1):
                md=info.get('doc_metadata',{})
                docs.append({'rank_selected':rank,'rank_rrf':next((j+1 for j,p in enumerate(pool) if norm(p[0])==norm(text)),None) if pool else None,
                             'article':md.get('Article'),'document':md.get('SoHieu'),'score':info.get('score'),'content':text,
                             'bert_snippet':extracts.get(s['end_ordinal'],{}).get(rank-1)})
            rounds.append({'iteration':i+1,'query':queries[i].get('query') if i<len(queries) else None,
                'grade':grades[i] if i<len(grades) else None,'docs':docs,'pool':pool,
                'cross_top5':receipt['cross_top5'] if receipt else None,'pool_path':str(receipt_path) if receipt else None})
        best=max(range(len(grades)),key=lambda i:grades[i]['relevance_score'])+1 if grades else None
        cases.append({**row,'position':n,'cosine':float(row['cosine']),'category':category(row),'checkpoint':str(dbpath),
                      'events':events,'calls':calls,'generators':generators,'rounds':rounds,'selected_iteration_by_native_strict_gt':best})
    assert len(cases)==85 and len({c['position'] for c in cases})==85
    OUT.mkdir(exist_ok=True)
    (OUT/'cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('CURRENT85 traces verified; Cross70 reused only on exact answer/key/score match, Union15 read fresh')


if __name__=='__main__':main()

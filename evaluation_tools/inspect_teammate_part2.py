"""Read-only validation/import of the teammate's exported part2 results.

No package code is executed, no inference/network, original artifacts untouched.
"""
from __future__ import annotations
import ast
import contextlib
import csv
from datetime import datetime,timezone,timedelta
import hashlib
import json
import math
from pathlib import Path
import shutil
import sqlite3
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation_tools.checkpoint_runtime import atomic_json,digest,file_hash

PACKAGE=Path('C:/Users/Admin/Downloads/LegalQA_Part2_223_472_Results')


def read_json(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def native_text_metrics():
    # Load the exact existing native text metric functions without invoking the
    # full scorer, which would initialize an embedding model.
    from rouge_score import rouge_scorer
    tree=ast.parse((ROOT/'source_research/Eval_System/eval_system.py').read_text(encoding='utf-8-sig'))
    parent=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='score')
    nodes=[n for n in parent.body if isinstance(n,ast.FunctionDef) and n.name in ('rouge_l','token_f1')]
    assert len(nodes)==2
    namespace={'scorer':rouge_scorer.RougeScorer(['rougeL'],use_stemmer=True)}
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),'native_metric_functions','exec'),namespace)
    return namespace


def validate_version(folder,dataset,functions):
    with (folder/'scored_predictions.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    with (folder/'completed_samples.jsonl').open(encoding='utf-8-sig') as f:raw=[json.loads(line) for line in f if line.strip()]
    records={item['sample_key']:item for item in raw}
    assert len(records)==len(raw)==len(rows)
    positions=[];methods=set();metric_errors=[]
    for row in rows:
        n=int(row['position']);assert 223<=n<=472
        expected=dataset[n-1];key=f'{n-1:06d}:{digest(expected)}'
        assert row['sample_key']==key and key in records
        stored=records[key];assert stored['position']==n
        for name in ('domain','question','answer'):
            assert row[name]==expected[name]==stored['record'][name]
        assert row['reference_answer']==row['answer']
        assert row['system_answer']==stored['record']['system_answer'] and row['system_answer'].strip()
        assert stored['record'].get('plan_tool')!='ERROR'
        for name in ('n_references','latency_ms'):assert int(row[name])==stored['record'][name]
        for metric,fn in [('rouge_l','rouge_l'),('token_f1','token_f1')]:
            actual=functions[fn](row['system_answer'],row['answer'])
            if not math.isclose(actual,float(row[metric]),abs_tol=1e-10):metric_errors.append({'position':n,'metric':metric,'stored':float(row[metric]),'recomputed':actual})
        assert math.isfinite(float(row['cosine']))
        methods.add(row['selection_method']);positions.append(n)
    assert len(set(positions))==len(positions)
    report=read_json(folder/'benchmark_report.json');means={m:sum(float(row[m]) for row in rows)/len(rows) for m in ('cosine','rouge_l','token_f1')}
    assert report['n_completed']==len(rows)==report['n_scored']
    assert all(math.isclose(report['overall'][m],v,abs_tol=1e-10) for m,v in means.items())
    assert not metric_errors,f'Native text metric mismatch: {folder.name}'
    missing=read_json(folder/'deferred_or_failed.json')['positions']
    assert not set(missing)&set(positions)
    meta=read_json(folder/'execution_metadata.json')
    return {'completed':len(rows),'positions':sorted(positions),'missing_in_original_part2':sorted(set(range(223,473))-set(positions)),
            'active_deferred_positions':missing,'metrics':means,'methods':sorted(methods),'model_id':meta['model_id'],
            'source_selection':meta['source_selection'],'budget_map':(meta.get('budget_policy')or{}).get('max_tokens_map'),
            'dataset_and_samplekey_match':True,'completed_answers_match_checkpoint_export':True,'native_rouge_token_f1_match':True,
            'cosine_check':'Stored arithmetic/source+modelhash lineage verified; cosine not re-embedded on this host'},rows


def main():
    stamp=datetime.now(timezone(timedelta(hours=7))).strftime('%Y%m%d_%H%M%S')
    out=ROOT/'runs'/('teammate_part2_import_'+stamp);out.mkdir(exist_ok=False)
    manifest=read_json(PACKAGE/'MANIFEST_SHA256.json')
    assert manifest['algorithm'].lower().replace('-','')=='sha256'
    entries=manifest['files'];mismatches=[]
    for relative,item in entries.items():
        path=(PACKAGE/relative).resolve()
        assert path.is_relative_to(PACKAGE.resolve()),'Manifest path escapes package'
        if not path.is_file():mismatches.append({'path':relative,'reason':'missing'});continue
        if path.stat().st_size!=item['bytes'] or file_hash(path)!=item['sha256']:
            mismatches.append({'path':relative,'reason':'size_or_sha256'})
    atomic_json(out/'manifest_validation.json',{'file_count':len(entries),'mismatches':mismatches})
    assert not mismatches,'Export manifest validation failed'
    with (ROOT/'source_research/Eval_System/eval_system_dataset.csv').open(encoding='utf-8',newline='') as f:dataset=list(csv.DictReader(f))
    with (PACKAGE/'dataset_original_722.csv').open(encoding='utf-8-sig',newline='') as f:external_dataset=list(csv.DictReader(f))
    assert dataset==external_dataset and len(dataset)==722
    functions=native_text_metrics();versions={};rows_by_version={}
    folders=[('root',PACKAGE)]+[(p.name,p) for p in sorted((PACKAGE/'versions').iterdir()) if p.is_dir()]
    for name,folder in folders:
        summary,rows=validate_version(folder,dataset,functions);versions[name]=summary;rows_by_version[name]=rows
        target=out/'validated_results'/name;target.mkdir(parents=True)
        for filename in ['scored_predictions.csv','completed_samples.jsonl','benchmark_report.json','deferred_or_failed.json']:
            shutil.copy2(folder/filename,target/filename)
    # Validate each exported SQLite snapshot read-only, including the full native
    # record against its matching structured export when a samples table exists.
    sqlite_checks=[]
    for path in sorted(PACKAGE.rglob('*.sqlite3')):
        with contextlib.closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
            integrity=db.execute('pragma integrity_check').fetchone()[0];assert integrity=='ok'
            tables={x[0] for x in db.execute("select name from sqlite_master where type='table'")}
            info={'path':str(path.relative_to(PACKAGE)),'integrity':integrity}
            if 'samples' in tables:
                records=dict(db.execute('select key,value from samples where completed=1'))
                version=path.relative_to(PACKAGE).parts[1]
                with (PACKAGE/'versions'/version/'completed_samples.jsonl').open(encoding='utf-8-sig') as f:
                    expected={x['sample_key']:x['record'] for line in f if line.strip() for x in [json.loads(line)]}
                assert set(records)==set(expected)
                assert all(json.loads(v)==expected[k] for k,v in records.items())
                info.update(completed=len(records),records_match_export=True)
            sqlite_checks.append(info)
    hashes=read_json(PACKAGE/'source_hashes.json');source_diffs=[]
    sources=hashes['recorded_business_sources_prompts_dataset']
    for name,value in sources.items():
        path=(ROOT/name).resolve();assert path.is_relative_to(ROOT)
        recorded=value['recorded_execution_sha256']
        if not path.is_file() or file_hash(path)!=recorded:source_diffs.append(name)
    meta=read_json(PACKAGE/'execution_metadata.json');foreign=meta['pipeline_identity']
    with contextlib.closing(sqlite3.connect((ROOT/'runs/sonnet55_laptop_part3_250_20261214/checkpoints/system_part3.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)) as db:
        local=read_json_value=db.execute("select value from meta where key='identity'").fetchone()[0]
        local=json.loads(local)['pipeline']
    model_diff=[name for name,value in foreign['model_files'].items() if local['model_files'].get(name)!=value]
    package_diff={name:{'local':local['packages'].get(name),'teammate':value} for name,value in foreign['packages'].items() if local['packages'].get(name)!=value}
    public_fields=['LLM_PROVIDER','OPENAI_BASE_URL','OPENAI_MODEL','MODEL_EMBEDDING','MODEL_EXTRACT','TOKENIZER','RERANK','MAX_LENGTH','STRIDE','N_BEST','MAX_ANSWER_LENGTH','DEVICE','MAX_ITERATIONS','GRADER_THRESHOLD']
    setting_diff={name:{'local':local['settings'].get(name),'teammate':foreign['settings'].get(name)} for name in public_fields if local['settings'].get(name)!=foreign['settings'].get(name)}
    cross=rows_by_version['root'];union=rows_by_version['06_union_retry_empty3_latest']
    cross_keys={r['sample_key'] for r in cross};union_keys={r['sample_key'] for r in union}
    root_equals_v2=rows_by_version['root']==rows_by_version['02_crossencoder_budget_retry'];assert root_equals_v2
    report={'package_path':str(PACKAGE),'manifest_sha256':file_hash(PACKAGE/'MANIFEST_SHA256.json'),
            'manifest_files_verified':len(entries),'sqlite_snapshots_checked':sqlite_checks,'dataset_722_exact_match':True,
            'versions':versions,'business_source_files_checked':len(sources),'business_source_differences':source_diffs,
            'model_hashes_checked':len(foreign['model_files']),'recorded_model_hash_differences':model_diff,
            'package_differences':package_diff,'public_setting_differences':setting_diff,
            'root_is_latest_crossencoder_snapshot':root_equals_v2,'part2_unique_completed':len(cross_keys|union_keys),
            'union_overlaps_crossencoder':len(cross_keys&union_keys),'full_part2_complete':len(cross_keys|union_keys)==250,
            'teammate_retry_budget_map':(meta.get('budget_policy')or{}).get('max_tokens_map'),
            'local_fresh_budget_map':{'planner':800,'query_expansion':4096,'grader':2048,'generator':8192,'checker':4096},
            'cosine_not_reembedded':True,'no_inference_or_api_calls':True,'input_package_unchanged':True,
            'not_a_uniform_same_budget_merged_benchmark':True}
    atomic_json(out/'inspection.json',report)
    lines=['# Kiểm tra gói kết quả máy thành viên','',f'Nguồn: {PACKAGE}',
        '',f"Đã đối chiếu{len(entries)}fileSHA256,12SQLiteintegrity/records,dataset722/samplekeys/text và nativeROUGE/TokenF1 của mọi phiên bản. Cosine kiểm trung bình vàlineage,khôngchạyembeddinglại.",
        '',f"Part2 có{len(cross_keys|union_keys)}/250câu khác nhau hoàn tất. CrossEncoder222;Union48 đều nằm trong222,khôngcộngthành270câu.",
        '', '| Phiên bản | Số completed | Cosine | ROUGE-L | Token-F1 gốc |','|---|---:|---:|---:|---:|']
    for name,v in versions.items():
        if name=='root':continue
        lines.append(f"| {name} | {v['completed']} | {v['metrics']['cosine']:.6f} | {v['metrics']['rouge_l']:.6f} | {v['metrics']['token_f1']:.6f} |")
    lines+=['','CrossEncoder còn thiếu28câu: '+', '.join(map(str,versions['root']['missing_in_original_part2'])),
        '', 'Union đang hoãn: '+', '.join(map(str,versions['06_union_retry_empty3_latest']['active_deferred_positions'])),
        '',f"Source/dataset/prompt: {len(sources)}hash đối chiếu,khác{len(source_diffs)}. Model/cache: {len(foreign['model_files'])}hashmanifestđốichiếuvớilineagelocal,khác{len(model_diff)}. Đây là xácminhhashđãghi,không tảiweightsmớitừmáybạn.",
        '', 'Khác thực thi: '+json.dumps(package_diff,ensure_ascii=False),
        '', 'Budget retry máy bạn:Planner2048,expansion8192,Grader2048,Generator16384,Checker2048;máynàyfreshPlanner800,expansion4096,Grader2048,Generator8192,Checker4096. Cảhai còn giữ các paidcallslegacy trongcheckpoint;không gọi là cùngmộtbudgetđồngnhất.',
        '', 'Đã lưu cácCSV/records/reportđượcđốichiếu trongvalidated_results/;chưasửabảngbaseline/khôngtựgộpUnionthànhCrossEncoder/khônglấp28câuthiếu. Cóthểlậpbảngtổnghợpcóprovenance,runtime/budget/thựcnghiệmkhácnhauphảiđượcghirõ.']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    atomic_json(ROOT/'runs/teammate_part2_import_latest.json',{'folder':str(out.relative_to(ROOT))})
    print(json.dumps({'folder':str(out),'verified_files':len(entries),'sqlite_snapshots':len(sqlite_checks),
                      'unique_part2':len(cross_keys|union_keys),'crossencoder_metrics':versions['root']['metrics'],
                      'union_metrics':versions['06_union_retry_empty3_latest']['metrics'],
                      'source_differences':len(source_diffs),'model_hash_differences':len(model_diff)},ensure_ascii=False),flush=True)


if __name__=='__main__':main()

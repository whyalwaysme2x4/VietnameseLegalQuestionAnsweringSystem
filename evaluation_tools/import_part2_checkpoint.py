"""Audited migration of verified teammate part2 work to a local execution run."""
import contextlib
import json
import os
from pathlib import Path
import sqlite3
import time

from evaluation_tools.checkpoint_runtime import atomic_json,digest,file_hash
from evaluation_tools.retry_deferred_budgets import table_fingerprints

ROOT=Path(__file__).resolve().parents[1]
FOREIGN=Path('C:/Users/Admin/Downloads/LegalQA_Part2_223_472_Results/versions/02_crossencoder_budget_retry/diagnostics/checkpoints/system_part2.sqlite3')
FOREIGN_BUDGETS={800:2048,4096:8192,500:2048,8192:16384,600:2048}
MISSING=[293,336,342,343,346,348,354,361,383,391,402,404,405,406,408,411,421,422,423,429,435,439,443,446,459,470,471,472]


def compatible(old,new):
    assert old['stage']==new['stage']=='system' and old['dataset']==new['dataset']
    a,b=old['pipeline'],new['pipeline']
    for name in ['files','model_files','options','python']:
        assert a[name]==b[name],f'Unapproved scientific lineage difference: {name}'
    public=['LLM_PROVIDER','OPENAI_BASE_URL','OPENAI_MODEL','MODEL_EMBEDDING','MODEL_EXTRACT','TOKENIZER','RERANK',
            'MAX_LENGTH','STRIDE','N_BEST','MAX_ANSWER_LENGTH','DEVICE','MAX_ITERATIONS','GRADER_THRESHOLD',
            'HALLUCINATION_CHECK_ENABLED','URL_QDRANT_LOCAL','EXIST_COLLECTION_NAME','YAML_PATH','PATH_INFOR']
    assert all(a['settings'].get(k)==b['settings'].get(k) for k in public),'Scientific settings differ'
    diffs={k:(a['packages'].get(k),b['packages'].get(k)) for k in set(a['packages'])|set(b['packages']) if a['packages'].get(k)!=b['packages'].get(k)}
    assert diffs=={'torch':('2.7.0+cu128','2.7.0+cu118')},'Unexpected package change'
    mapping=a['retry_budget_policy']['policy']['max_tokens_map']
    assert {int(k):v for k,v in mapping.items()}==FOREIGN_BUDGETS
    return diffs


def prepare_import(path,new_identity,scope):
    path=Path(path)
    if path.exists():
        with contextlib.closing(sqlite3.connect(path)) as db:
            actual=json.loads(db.execute("select value from meta where key='identity'").fetchone()[0])
            assert actual==new_identity,'Local imported checkpoint identity changed'
            assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
        return
    probe=json.loads((ROOT/'runs/finish_remaining30_20261214/part2_offline_replay_probe.json').read_text())
    assert probe['all_pass'] and len(probe['cases'])==28 and probe['source_sha256']==file_hash(FOREIGN)
    assert all(row['pass'] for row in probe['cases'])
    assert (scope['part'],scope['first'],scope['last'],scope['count'])==(2,223,472,250)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name('importing_system_part2.sqlite3')
    assert not temporary.exists(),'Unfinished import artifact needs inspection before retry'
    with contextlib.closing(sqlite3.connect(FOREIGN.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as source:
        assert source.execute('pragma integrity_check').fetchone()[0]=='ok'
        old=json.loads(source.execute("select value from meta where key='identity'").fetchone()[0])
        differences=compatible(old,new_identity)
        before=table_fingerprints(source)
        old_scope=json.loads(source.execute("select value from meta where key='partition'").fetchone()[0])
        assert all(old_scope[k]==scope[k] for k in ['part','first','last','count','full_total','dataset_sha256','keys'])
        completed=dict(source.execute('select key,value from samples where completed=1'))
        assert len(completed)==222
        assert sorted(int(k.split(':')[0])+1 for k in set(scope['keys'])-set(completed))==MISSING
        with contextlib.closing(sqlite3.connect(temporary)) as dest:
            source.backup(dest);assert dest.execute('pragma integrity_check').fetchone()[0]=='ok'
            assert table_fingerprints(dest)==before
            receipt={'source_sha256':file_hash(FOREIGN),'source_identity_hash':digest(old),'target_identity_hash':digest(new_identity),
                'scientific_files_models_settings_verified':True,'package_differences':differences,
                'preserved_tables':before,'completed_preserved':222,'completed_digest':digest(completed),
                'target_positions':MISSING,'all28_cached_chains_offline_verified':True,
                'max_tokens_map_preserved':FOREIGN_BUDGETS,'foreign_identity_retained_in_meta':True,
                'reason':'User authorized finishing missing30 on this laptop, including28 teammate samples. Execution environment migration only.',
                'created_epoch':time.time()}
            with dest:
                for key,value in [('identity',new_identity),('identity_hash',digest(new_identity)),('partition',scope),
                                  ('import_source_identity',old),('import_source_partition',old_scope),('part2_import_receipt',receipt)]:
                    dest.execute('insert or replace into meta(key,value) values (?,?)',(key,json.dumps(value,ensure_ascii=False,sort_keys=True)))
            assert table_fingerprints(dest)==before
    os.replace(temporary,path)
    atomic_json(path.parent/'part2_import_receipt.json',receipt)

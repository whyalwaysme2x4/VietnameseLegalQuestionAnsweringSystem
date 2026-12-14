"""Measure native vs reused Qdrant connection, same query/filter/index, no LLM."""
from pathlib import Path
import copy
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation_tools import sonnet55_original_full as suite
from evaluation_tools.checkpoint_runtime import RunLock,atomic_json,file_hash
RUN=ROOT/'runs/sonnet55_laptop_part1_222_20261214'

def main():
    with RunLock(RUN/'coordinator.lock'),RunLock(suite.RUN/'coordinator.lock'):
        suite.configure(RUN)
        import torch
        torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        from source.core.config import Settings
        from source.model.embedding_model import Sentences_Transformer_Embedding
        from source.data.vectordb.qdrant import Qdrant_Vector
        from source.search.utils_search import Qdrant_Utils
        from pyvi import ViTokenizer
        settings=Settings();suite.ensure_index()
        embedding=Sentences_Transformer_Embedding(settings);vector=Qdrant_Vector(settings,embedding);search=Qdrant_Utils(vector)
        fixture=json.loads((ROOT/'runs/sonnet55_frozen_selection_ab10_20261214/frozen/question_10_round1.json').read_text(encoding='utf-8'))
        queries=[ViTokenizer.tokenize(q) for q in fixture['queries']]
        embedding.embeddings_bkai.embed_query(queries[0]);torch.cuda.synchronize()
        outputs={};times={};original_open=vector.Open_Qdrant
        for mode in ['native','cached','cached_ipv4']:
            if mode!='native':
                original_settings=vector.setting
                if mode=='cached_ipv4':
                    vector.setting=copy.copy(original_settings)
                    vector.setting.URL_QDRANT_LOCAL=vector.setting.URL_QDRANT_LOCAL.replace('://localhost:', '://127.0.0.1:')
                connection=original_open();vector.setting=original_settings
                vector.Open_Qdrant=lambda:connection
            started=time.perf_counter();outputs[mode]=[search.search_documents(q) for q in queries];torch.cuda.synchronize();times[mode]=time.perf_counter()-started
        equal=True;delta=0
        for mode in ['cached','cached_ipv4']:
            for before,after in zip(outputs['native'],outputs[mode]):
                equal &= [(d.page_content,d.metadata) for d,s in before]==[(d.page_content,d.metadata) for d,s in after]
                delta=max(delta,max(abs(a[1]-b[1]) for a,b in zip(before,after)))
        report={'query_count':len(queries),'times_seconds':times,'document_content_metadata_order_exact':bool(equal),
                'max_abs_score_delta':delta,'valid':bool(equal and delta<=1e-6),'api_calls':0,'script_sha256':file_hash(Path(__file__))}
        atomic_json(RUN/'calibration_connection.json',report);print(json.dumps(report))
        assert report['valid']

if __name__=='__main__':main()

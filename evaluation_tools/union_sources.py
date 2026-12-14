"""Union selection and explicitly mixed-method result assembly."""
import copy
from evaluation_tools.checkpoint_runtime import digest

METRICS=('cosine','rouge_l','token_f1')

def clean(text):
    for a,b in [('_',' '),(' .','.'),(' ,',','),(' !','!'),(' ?','?'),(' :',':'),(' ;',';')]:text=text.replace(a,b)
    return text

def chunk_key(doc):
    text,info=doc
    return clean(text),digest(info['doc_metadata'])

def union_top5(pool,cross):
    if not pool or not cross:raise ValueError('Union requires both RRF pool and successful CrossEncoder top5')
    normalized=[(clean(text),copy.deepcopy(info)) for text,info in pool]
    lookup={chunk_key(d):d for d in normalized}
    if len(lookup)!=len(normalized):raise ValueError('Ambiguous pool chunk identity')
    cross_keys=[chunk_key(d) for d in cross[:5]]
    if any(k not in lookup for k in cross_keys):raise ValueError('CrossEncoder chunk escaped the same RRF pool')
    keys=list(dict.fromkeys([chunk_key(d) for d in normalized[:5]]+cross_keys))
    result=[lookup[k] for k in keys]
    assert len(result)<=10
    return result

def merge_mixed(baseline,union,selected):
    """Replace exactly the specified cases, never choose results by score."""
    selected=set(selected);original={int(r['position']):r for r in baseline}
    fresh={int(r['position']):r for r in union}
    assert len(original)==len(baseline) and len(fresh)==len(union)
    assert set(fresh)==selected and selected<=set(original)
    result=[]
    for n,old in sorted(original.items()):
        value=fresh[n] if n in selected else old
        assert all(value[k]==old[k] for k in ['question','answer','domain'])
        row={k:v for k,v in value.items() if k not in METRICS}
        row['selection_method']='union_rrf5_cross5' if n in selected else 'crossencoder_top5_baseline'
        for key in METRICS:row['baseline_'+key]=float(old[key])
        result.append(row)
    return result

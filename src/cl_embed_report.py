"""Audit and combine dense and sparse retrieval from the same public input."""
from cl_memory_rank import *
PUBLIC=RANKDIR/'public'
MODELS=['e5base','minilm']
def restore(m):
    runfile,=(ROOT/'runs').glob('dolrank_'+m+'_*/complete.json')
    details=json.loads(runfile.read_text());base=runfile.parent
    assert all(sha(base/'code'/f)==v for f,v in json.loads((base/'hashes.json').read_text()).items())
    assert details['rev']==json.loads((ROOT/'env'/f'{m}.json').read_text())['revision']
    assert details['embeddings']==sha(base/'enc.npz')
    assert details['max_length']==(256 if m=='minilm'else 512)
    with np.load(base/'enc.npz',allow_pickle=False)as f:arrays=dict(f)
    for n in NAMES:
        log=details['input'][n]
        assert log['source']==sha(PUBLIC/(n+'.json'))
        for kind,k in [('docs','d'),('queries','q')]:
            z=arrays[n+'_'+k]
            assert z.shape==(log[kind]['n'],384 if m=='minilm'else 768)
            assert np.isfinite(z).all()and np.allclose(np.linalg.norm(z,axis=1),1,atol=2e-5)
        print(m,n,'truncated',log['docs']['truncated'],log['queries']['truncated'])
    return arrays
def blend(orders,k=60):
    fusion=np.zeros_like(orders[0],dtype=np.float64)
    for x in orders:
        inv=np.argsort(x,axis=1)
        fusion+=1/(inv+k+1)
    return np.argsort(-fusion,axis=1,kind='stable')
def collect():
    ref=RANKDIR/'lexical.npz'
    assert sha(ref)=='ae786f12bbc91302de2bbe60376ac3c804650981df725294fbd74be79b8efda0'
    with np.load(ref,allow_pickle=False)as f:lex=dict(f)
    evidence={m:restore(m)for m in MODELS}
    metrics=[];panels={};d={}
    for name in NAMES:
        ids,docs,items,q=fields(name)
        assert json.loads((PUBLIC/f'{name}.json').read_text())==dict(ids=ids,docs=docs,tasks=items,queries=q)
        ranking={k:lex[name+'_'+k]for k in ('bm25','tfidf')}
        for m,r in evidence.items():
            score=r[name+'_q']@r[name+'_d'].T
            assert np.isfinite(score).all()
            ranking[m]=np.argsort(-score,axis=1,kind='stable')
        ranking['rrf2']=blend([ranking[k]for k in ('bm25','e5base')])
        ranking['rrf4']=blend([ranking[k]for k in ('bm25','e5base','tfidf','minilm')])
        for k,x in ranking.items():
            evaluate(name,k,ids,items,x,metrics)
            panels[name+'_'+k]=x.astype(np.int16)
    report(metrics,'combined')
    p=RANKDIR/'combined.npz';np.savez_compressed(p,**panels)
    print('verified',len(metrics),sha(p),flush=True)
if __name__=='__main__':collect()

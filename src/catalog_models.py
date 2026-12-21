"""Verify and concatenate out-of-database price forecasts. Baselines use task texts and names only."""
from collections import Counter
from functools import lru_cache
import numpy as np,math,json,re
from catalog_data import ROOT,DST,sources,inputs,verified,sample,read,sha,public,foldmap
from schema_pair import scores,lexgrid,tie

def tokenizer(x):
    words=re.findall('[a-z0-9]+',x.lower())
    return [w[:-3]+'y'if w.endswith('ies')else w.removesuffix('s')for w in words]
def bm25(q,t):
    docs=[Counter(tokenizer(a))for a in t]
    df=Counter(w for d in docs for w in d);L=max(.1,np.mean([sum(d.values())for d in docs]))
    n=len(docs)
    idf={w:math.log(1+(n-f+.5)/(f+.5))for w,f in df.items()}
    K=[1.2*(.25+.75*sum(z.values())/L)for z in docs]
    return np.array([[sum(idf.get(w,0.)*v[w]*2.2/(v[w]+K[i])for w in tokenizer(s))for i,v in enumerate(docs)]for s in q])
@lru_cache(None)
def baseline():
    info=read(public('questions'))
    out={m:scores(m,'questions')for m in ['olmo1','olmo7','olmo13']}
    for k,fn in [('lex',lexgrid),('bm25',bm25)]:
        out[k]={db:fn(info[db]['tasks'],info[db]['actions'])for db in foldmap()}
    return out

def calibrated(model,tag,partial=False):
    base=scores(model,'questions')
    z={};jobs=[];stats=[]
    for fold in range(3):
        files=list((ROOT/'runs').glob(f'catalog263_{tag}_{model}_{fold}_*/complete.json'))
        if partial and not files:continue
        assert len(files)==1,(model,tag,fold,len(files))
        d=files[0].parent
        a=read(d/'args.json');meta=read(d/'complete.json')
        assert all(sha(d/k)==v for k,v in meta['outputs'].items())
        assert all(sha(d/'code'/k)==v for k,v in read(d/'hashes.json').items())
        assert sha(public('questions'))==meta['source']
        text,names,spans=inputs(fold)
        assert names==meta['dbs'] and spans==meta['spans'] and len(text)==meta['inputs']
        states=dict(np.load(d/'logits.npz'));index=dict(np.load(d/'indices.npz'));loss=dict(np.load(d/'trajectory.npz'))
        max_err=0.
        for db,(start,k,n) in zip(names,spans):
            assert foldmap()[db]==fold
            for key,val in states.items():
                t=val[start:start+k*n].astype(float).reshape(k,n)
                assert np.isfinite(t).all()
                if key=='base':
                    max_err=max(max_err,np.max(abs(t-base[db])))
                assert db not in z.setdefault(key,{})
                z[key][db]=t
        # Dynamic kernels and different batched shapes can differ slightly.
        assert max_err<.55,(model,fold,max_err)
        info=dict(job=d.name.rsplit('_',1)[-1],tag=tag,fold=fold,model=model,seed=a['seed'])
        jobs.append(dict(**info,inputs=len(text),seconds=meta['wall'],basegap=max_err))
        for item in meta['stats']:
            mode=item['mode']
            bank,n,h=verified(mode,fold,a['closed'])
            assert h==item['hashes']and n==item['profiles']and len(bank)==item['bank']
            assert not set(names)&{x['db']for x in bank}
            assert np.array_equal(sample(bank,a['bs']*a['steps'],a['seed'],mode=='scramble'),index[mode])
            assert loss[mode].shape==(a['steps'],2) and np.isfinite(loss[mode]).all()
            assert item['log']['steps']==a['steps']
            stats.append(dict(**info,**{k:v for k,v in item.items()if k not in ('hashes','log')},**item['log']))
    if not partial:assert all(set(t)==set(foldmap())for t in z.values())
    return z,jobs,stats
def guides(include=()):
    result=baseline().copy()
    for m,tag in include:
        z,_,_=calibrated(m,tag)
        for key,x in z.items():
            if key=='base':continue
            result[m+'_'+tag+'_'+key]=x
    return result

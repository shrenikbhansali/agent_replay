"""Read pointwise widths from a replay of the archived bootstrap draws.

Requires the original local panel caches and NumPy, independent of the exact
offline proofs. The input arguments are the cached panel root, the four
alternate generator caches, and the preprocessed PPE directory.
"""
from pathlib import Path
import json,sys,zipfile
import numpy as np
from histogram_check import records
from rank2.trajectory import exact

def cached(tag,p,panels,generators,ppe):
    if tag.startswith('ppe_'):
        task=tag[4:]
        record=json.loads((ppe/(task+'.json')).read_bytes())
        assert record['index']==p['source']['pin'] and record['models'][:13]==p['models']
        good=np.ones(record['n'],bool)
        with zipfile.ZipFile(ppe/'data.zip') as archive:
            for model,row in record['files'].items():
                if not row['errors']:continue
                items=json.loads(archive.read(f'data/{task}_best_of_k/{model}.json'))
                items.sort(key=lambda r:(r['question_id'],r['model_name']))
                bad=np.array([any(r[f'score_{i}']=='$ERROR$' for i in range(1,33)) for r in items])
                good&=~bad
        with np.load(ppe/(task+'.npz'),allow_pickle=False) as z:
            return z['y'][good],z['scores'][good,:,:13],z['groups'][good],np.zeros(good.sum(),int)
    path=generators/(tag+'.npz') if tag in ('h6','h7','llama_gsm','llama_math') else panels/(tag+'_deployment.npz')
    with np.load(path,allow_pickle=False) as z:
        assert z['models'].tolist()==p['models']
        mask=z['strata']=='deployment' if tag.startswith('llama') else slice(None)
        s=np.take_along_axis(z['s'],z['same'][...,None],axis=1)[mask]
        return z['y'][mask],s,np.arange(len(s)),z['strata'][mask]

def extract(tag,p,paths):
    y,s,ids,strata=cached(tag,p,*paths)
    n,t,j=s.shape
    assert (n,t,j)==(p['n'],p['t'],p['j'])
    assert len(set(ids))==p['clusters'] and p['draws']==4096
    q,num,den,_,_,w=exact(y,s)
    assert num.tolist()==[[int(x) for x in r] for r in p['exact_num']] and int(p['exact_den'])==den
    mu=(q@w).mean(0)
    np.testing.assert_allclose(mu,p['utility'],rtol=0,atol=1e-12)
    rng=np.random.default_rng(p['seed'])
    order=np.argsort(-mu,axis=0,kind='stable')
    idx=np.arange(t)
    db=[];mx=[]
    for step in range(32):
        cnt=np.zeros((128,n))
        for stratum in np.unique(strata):
            mask=strata==stratum
            groups,inv=np.unique(ids[mask],return_inverse=True)
            m=len(groups)
            cnt[:,mask]=rng.multinomial(m,np.full(m,1/m),128)[:,inv]
        cnt/=cnt.sum(1)[:,None]
        e=(cnt@q.reshape(n,-1)).reshape(128,j,t)@w-mu
        mx.append(np.ptp(e,axis=1).max(1))
        db.append(abs(e[:,order[0],idx]-e[:,order[1],idx]))
    b=float(np.quantile(np.concatenate(mx),.95))
    assert abs(b-p['bands']['fband'][0])<1e-12,(tag,b,p['bands']['fband'][0])
    point=np.quantile(np.concatenate(db),.95,axis=0)
    assert max(point)<b+1e-12
    print(tag,'verified',b,flush=True)
    return {str(k):[int(order[0,k-1]),int(order[1,k-1]),float(point[k-1])]
            for k in range(2,t+1) if k&(k-1)}

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    data={tag:extract(tag,p,list(map(Path,sys.argv[1:4]))) for tag,_,p in records()}
    with Path(sys.argv[4]).open('x') as fp:json.dump(data,fp,sort_keys=True)

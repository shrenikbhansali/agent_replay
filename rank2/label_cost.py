"""Paired and segment baselines when the budget is exactly the Full contrast support."""
import numpy as np
from rank2.mt_eval import choose,Calibrator,normalize,group_weights,label_support
from rank2.label_design import draw,selection
import hashlib
SEED=2026123104
TRIALS=512

def stream(*keys):
    return int.from_bytes(hashlib.sha256(repr((SEED,)+keys).encode('utf-8')).digest()[:8],'big')

def freq(v):
    return np.bincount(choose(v),minlength=v.shape[-1]).tolist()

def paired_score(s,y,w,a,b):
    """Optimize a common tie threshold per judge and draw, with the same pairs."""
    assert a.shape==b.shape and a.ndim==2
    t=y.shape[1];h=y.ravel()
    assert np.array_equal(a//t,b//t) and np.all(a!=b)
    dh=h[a]-h[b]
    true=np.sign(dh)
    wt=normalize(w[a//t])
    out=[]
    for m in range(s.shape[2]):
        x=s[:,:,m].ravel()
        dx=x[a]-x[b]
        now=np.sign(dx)==true
        base=(wt*now).sum(1)
        gain=wt*((true==0).astype(float)-now)
        dist=abs(dx)
        order=dist.argsort(1,kind='stable')
        ds=np.take_along_axis(dist,order,axis=1)
        gains=np.cumsum(np.take_along_axis(gain,order,axis=1),1)
        gains[:,:-1][ds[:,:-1]==ds[:,1:]]=-np.inf
        out.append(base+np.maximum(0,gains.max(1)))
    return np.stack(out,1)

def random_pairs(n,t,budget,trials,seed):
    """A uniform matching per row, then a simple random sample of those edges."""
    m=min(n*(t//2),budget//2)
    rng=np.random.default_rng(seed)
    pairs=rng.permuted(np.broadcast_to(np.arange(n*t).reshape(n,t),(trials,n,t)),axis=2)
    pairs=pairs[:,:,:2*(t//2)].reshape(trials,-1,2)
    order=rng.permuted(np.broadcast_to(np.arange(pairs.shape[1]),pairs.shape[:2]),axis=1)[:,:m]
    a,b=np.take_along_axis(pairs,order[:,:,None],axis=1).transpose(2,0,1)
    v=np.sort(np.c_[a,b],axis=1)
    assert np.all(v[:,1:]!=v[:,:-1])
    return a,b

def support(d,trials=TRIALS):
    s=d.scores;y=d.grade()
    n,t,j=s.shape;w=group_weights(d.groups)
    relevant=label_support(s)
    b=int(relevant.sum())
    z=selection(s,w)[-1]
    assert np.array_equal(np.ptp(z,axis=0)>0,relevant.ravel())
    yn=np.where(relevant,y,0)
    score=z@yn.ravel()
    assert np.ptp(score-z@y.ravel())<1.e-10
    size=b//t
    assert size>0
    ss=draw(np.full(n,size/n),trials,stream(d.key,d.part,'equal','rows'))
    W=normalize(ss*w[None])
    pair=np.stack([Calibrator(s[:,:,u],y).optimize(W)[0] for u in range(j)],1)
    v=s==s.max(1,keepdims=True)
    avg=(v*y[:,:,None]).sum(1)/v.sum(1)
    whole=W@avg
    a,c=random_pairs(n,t,b,trials,stream(d.key,d.part,'equal','pairs'))
    edges=paired_score(s,y,w,a,c)
    return dict(cap=b,whole=size*t,sparse=2*a.shape[1],reads_per_slot=len(d.humans),
        exact=int(choose(score)),counts=dict(WholeFull=freq(whole),WholePair=freq(pair),SparsePair=freq(edges)),
        max_ties=v.sum(1).mean(0).tolist(),consensus_rows=int((~relevant.any(1)).sum()))

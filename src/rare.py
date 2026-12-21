"""An executable one-batch design for any fixed linear metrics on a binary pair.

First observations are codes 0,1 for side X and 2,3 for side Y. A request
costs one further bit on that same row. See notes/43. No gold pairs here.
"""
from dataclasses import dataclass
import numpy as np


def formulas(f):
    f=np.asarray(f,dtype=float).reshape(2,2,-1)
    g=[];eta=[]
    for side in [0,1]:
        z=f if side==0 else f.swapaxes(0,1)
        for t in (0,1):
            g.append(z[1-t]);eta.append(z[t]-z[1-t])
    return np.asarray(g),np.asarray(eta)


def rarest(count):
    """Choose the least common endpoint grade. Ties use log-code order."""
    count=np.asarray(count)
    assert count.shape[-1]==4
    sizes=np.repeat(count.reshape(*count.shape[:-1],2,2).sum(-1),2,axis=-1)
    return np.argmin(np.where(sizes>0,count/sizes.clip(1),np.inf),axis=-1)


@dataclass(frozen=True)
class Fold:
    idx:np.ndarray
    orient:int
    selected:np.ndarray
    use_srs:bool
    log:np.ndarray


def plan(first,budget,rng,folds=None,orientation=None):
    """Return selections based only on the common log. Orientation overrides use one whole fold."""
    first=np.asarray(first,dtype=int)
    assert np.all((0<=first)&(first<4))
    n=len(first)
    assert 2<=budget<=n
    if orientation is not None:
        assert 0<=orientation<=3
        folds=[np.arange(n)];orients=[orientation];spend=[budget]
    else:
        if folds is None:folds=np.array_split(rng.permutation(n),2)
        assert np.array_equal(np.sort(np.concatenate(folds)),np.arange(n))
        assert [len(t) for t in folds]==[(n+1)//2,n//2]
        orients=[int(rarest(np.bincount(first[ids],minlength=4))) for ids in folds[::-1]]
        spend=[(budget+1)//2,budget//2]
    requests=[]
    for ids,ell,B in zip(folds,orients,spend):
        log=first[ids]
        no_split=bool((log<2).all() or (log>=2).all())
        valid=ids if no_split else ids[log==ell]
        selected=rng.choice(valid,size=min(len(valid),B),replace=False)
        requests.append(Fold(ids,ell,selected,no_split,log))
    return requests


def estimate(request,answers,f):
    """Estimate all objectives using only returned, previously unknown endpoint bits."""
    assert set(answers)==set(np.concatenate([v.selected for v in request]))
    f=np.asarray(f,dtype=float).reshape(2,2,-1)
    g,eta=formulas(f)
    result=np.zeros(f.shape[2])
    n=0
    for r in request:
        ell=r.orient
        vals=np.array([answers[i] for i in r.selected],dtype=int)
        assert np.isin(vals,[0,1]).all()
        if r.use_srs:
            index=dict(zip(r.idx,r.log))
            obs=np.array([index[i] for i in r.selected])
            x=np.where(obs<2,obs,vals)
            y=np.where(obs>=2,obs%2,vals)
            value=f[x,y].mean(0)
        else:
            side=(r.log//2)==(ell//2)
            value=g[ell,r.log[~side]%2].mean(0)
            M=int((r.log==ell).sum())
            if M:value=value+M/side.sum()*eta[ell,vals].mean(0)
            else:assert not len(vals)
        result+=len(r.idx)*value
        n+=len(r.idx)
    return result/n

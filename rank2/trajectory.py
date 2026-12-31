"""Exact finite best-of-k curves and pairwise crossings under common grades."""
from itertools import combinations
from math import comb,lcm
from pathlib import Path
import json,os,sys
import numpy as np

def block_data(y,s):
    # Input labels n x T and scores n x T x J.
    n,t,j=s.shape
    if y.shape!=(n,t) or not (np.isfinite(s).all() and ((y==0)|(y==1)).all()):
        raise ValueError('Expected finite aligned scores and binary grades')
    z=s.transpose(0,2,1)
    rank=np.argsort(-z,axis=2,kind='stable')
    g=np.take_along_axis(y[:,None,:],rank,2).reshape(-1,t)
    v=np.take_along_axis(z,rank,2).reshape(-1,t)
    change=np.column_stack([np.ones(n*j,bool),v[:,1:]!=v[:,:-1]])
    start=np.flatnonzero(change)
    size=np.diff(np.append(start,n*t*j))
    pos=np.add.reduceat(g.ravel().astype(np.int64),start)
    shape=n,j,t
    return np.repeat(pos,size).reshape(shape),np.repeat(size,size).reshape(shape)

def exact(y,s):
    """Return tie-integrated n x J x T profiles, pooled integer profiles and curve."""
    n,t,j=s.shape
    a,b=block_data(y,s)
    scale=lcm(*range(1,t+1))
    den=scale*n
    p=np.zeros((j,t),object)
    for h in np.unique(b):
        p+=(a*(b==h)).sum(0).astype(object)*(scale//int(h))
    assert all(v==scale*int(y.sum()) for v in p.sum(1))
    w=np.array([[comb(t-1-i,k) for k in range(t)] for i in range(t)],object)
    d=np.array([den*comb(t,k) for k in range(1,t+1)],object)
    num=p@w
    return a/b,p,den,num,d,w.astype(float)/np.array([comb(t,k) for k in range(1,t+1)])

def bootstrap(curves,strata,seed,reps):
    n,j,t=curves.shape
    rng=np.random.default_rng(seed)
    delta=curves-curves.mean(0)
    maxima=[]
    for start in range(0,reps,128):
        counts=np.zeros((min(128,reps-start),n))
        for s in np.unique(strata):
            sel=strata==s
            m=int(sel.sum())
            counts[:,sel]=rng.multinomial(m,np.full(m,1/m),len(counts))
        eps=(counts@delta.reshape(n,-1)/n).reshape(len(counts),j,t)
        maxima.extend(np.ptp(eps,axis=1)[:,1:].max(1))
    return dict(seed=seed,reps=reps,uniform95=float(np.quantile(maxima,.95)),
                uniform_three=float(np.quantile(maxima,1-.05/3)))

def describe(y,s,models,strata,seed=None,reps=4096):
    prof,p,den,num,d,w=exact(y,s)
    n,t,j=s.shape
    u=(num/d).astype(float)
    curves=prof@w
    np.testing.assert_allclose(curves.mean(0),u,atol=1e-12,rtol=0)
    pairs=[]
    for i,h in combinations(range(j),2):
        sig=num[i]-num[h]
        assert sig[0]==0
        ks=[k for k,v in enumerate(sig) if v]
        edges=[[int(k+1),int(l+1)] for k,l in zip(ks,ks[1:]) if sig[k]*sig[l]<0]
        diff=u[i]-u[h]
        first=bool(ks and sig[ks[0]]>0)
        dp=p[i]-p[h] if first else p[h]-p[i]
        pre=np.cumsum(dp);sec=np.cumsum(pre)
        assert pre[-1]==0 and abs(int(sec[-1]))==abs(int(sig[1]))
        if min(sec)>=0:assert not edges
        pairs.append(dict(i=i,j=h,tied_at_2=not bool(sig[1]),edges=edges,low=float(diff.min()),
            high=float(diff.max()),weakest_reversal=float(min(-diff.min(),diff.max())) if edges else 0.,
            prefix_dominance=bool(min(pre)>=0),twice_dominance=bool(min(sec)>=0)))
    report=dict(n=n,t=t,j=j,models=list(models),grade_profile=(p/den).tolist(),
                exact_num=[[str(v) for v in row] for row in p],exact_den=str(den),
                utility=u.tolist(),leaders=[np.flatnonzero(a==max(a)).tolist() for a in num.T],
                pairs=pairs,counts=dict(crossed=sum(bool(z['edges']) for z in pairs),
                material=sum(z['weakest_reversal']>=.01 for z in pairs),
                prefix=sum(z['prefix_dominance'] for z in pairs),
                twice=sum(z['twice_dominance'] for z in pairs)))
    if seed is not None:report['bootstrap']=bootstrap(curves,strata,seed,reps)
    return report

def run(task,role):
    from rank2.decision import load,PRIMARY,K,auc,ROOT
    from rank2.utility import utility
    x=load(task,role).cached()
    seed=9602600+PRIMARY.index(task)*10000+100*['pilot','selection','deployment'].index(role)
    z=describe(x.y,x.s,x.models,x.strata,seed)
    z.update(task=task,role=role,sha256=x.fingerprint())
    u=np.array(z['utility'])
    for k in [1,2,K[task],z['t']]:
        np.testing.assert_allclose(utility(x.y,x.s,k).mean(0),u[:,k-1],atol=1e-12,rtol=0)
    q=auc(x.y,x.s)
    t=z['t'];n=x.y.sum(1).astype(float)
    k2=np.mean((n[:,None]*(n[:,None]-1)/2+np.nan_to_num(q)*(n*(t-n))[:,None])/comb(t,2),axis=0)
    np.testing.assert_allclose(u[:,1],k2,atol=1.e-12,rtol=0)
    z['auc']=np.nanmean(q,axis=0).tolist()
    if role=='deployment':
        d=json.loads((ROOT/f'rank2/evidence/decision/{task}_main.json').read_text())
        np.testing.assert_allclose(u[:,K[task]-1],d['utility'],atol=1e-12,rtol=0)
    return z
if __name__=='__main__':
    from rank2.decision import save,PRIMARY
    for task in sys.argv[1:]:
        assert task in PRIMARY
        for role in ('pilot','selection','deployment'):
            z=run(task,role)
            print(task,role,z['counts'],z['bootstrap'],flush=True)
            save(Path(os.environ['RANK_PRIVATE'])/f'{task}_{role}_curve.json',z)

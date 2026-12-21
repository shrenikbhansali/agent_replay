"""Allocate credit among four presentations of the same successful action."""
import sqlite3,os,itertools,sys
from pathlib import Path
import numpy as np
from new878 import ROOT,hx,sha,load,put,LOCK
OUT=ROOT/'results/program/879'
PLAN=ROOT/'notes/879_pre.md'
RECORD=OUT/'checked.json'
METHODS='TICUDH'
SIGNS=np.array([1.,-1.,-1.,1.])
def pins():
    return {str(f.relative_to(ROOT)):sha(f)for f in [PLAN,Path(__file__).resolve(),LOCK]}
def margins(x):
    return np.stack([x[...,0]+x[...,1],x[...,2]+x[...,3],x[...,0]+x[...,2],x[...,1]+x[...,3]],-1)
def actions(y):
    # Shape (..., successful records in the step, displays).
    assert y.ndim>=2 and y.shape[-1]==4 and np.all((y==1)|(y==0))
    n=y.sum(-1,keepdims=True)
    assert (n>0).all()
    m=margins(y)
    ind=m[...,[0,0,1,1]]*m[...,[2,3,2,3]]/n
    base=(y-ind)[...,0]
    a=-np.minimum(ind[...,0],ind[...,3])
    b=np.minimum(ind[...,1],ind[...,2])
    target=base.sum(-1,keepdims=True)
    assert np.all(base>=a-1e-10)and np.all(base<=b+1e-10)
    lo=np.min(a,axis=-1,keepdims=True)
    hi=np.max(b,axis=-1,keepdims=True)
    for _ in range(52):
        mid=(lo+hi)/2
        left=np.clip(mid,a,b).sum(-1,keepdims=True)<target
        lo=np.where(left,mid,lo);hi=np.where(left,hi,mid)
    shift=np.clip((lo+hi)/2,a,b)
    constrained=ind+shift[...,None]*SIGNS
    constrained[np.abs(constrained)<1e-12]=0.
    uniform=n*np.full(4,.25)
    hard=np.where(n==4,uniform,(1-y)*n/np.maximum(4-n,1))
    g=dict(T=y.astype(float),I=ind,C=constrained,U=uniform,D=n*np.array([1.,0.,0.,0.]),H=hard)
    return g
def validate(y,g):
    assert list(g)==list(METHODS)
    n=y.sum(-1)
    for v,w in g.items():
        assert y.shape==w.shape and np.all(w>=0)and np.allclose(w.sum(-1),n,atol=1e-10,rtol=0.)
        if v in 'IC':assert np.allclose(margins(w),margins(y),atol=1e-10,rtol=0.)
    assert np.allclose(g['C'].sum(-2),y.sum(-2),atol=1e-10,rtol=0.)
    assert np.allclose(g['I'][...,0]*g['I'][...,3],g['I'][...,1]*g['I'][...,2])
    assert np.all(np.square(g['C']-g['I']).sum((-2,-1))<=np.square(y-g['I']).sum((-2,-1))+1e-10)
def allocation(matrix):
    y=np.asarray(matrix,dtype=float)
    g=actions(y);validate(y,g)
    return g
def check():
    num=0;distance=0.;change=0
    for length in range(1,5):
        patterns=[x for x in itertools.product((0,1),repeat=4)if sum(x)]
        idx=np.array(list(itertools.product(range(len(patterns)),repeat=length)))
        y=np.array(patterns,dtype=float)[idx]
        g=allocation(y)
        # Independent proof of the projection optimum. No feasible transfer of a positive
        # amount of diagonal mass between two rows can have a negative derivative.
        w=g['C'];d=w[...,0]-g['I'][...,0]
        canadd=(np.min(w[...,[1,2]],-1)>1e-10)
        cansub=(np.min(w[...,[0,3]],-1)>1e-10)
        high=np.where(cansub,d,-np.inf).max(-1)
        low=np.where(canadd,d,np.inf).min(-1)
        assert np.all(high<=low+1e-10)
        num+=len(y)
        delta=np.abs(g['C']-y).sum((-1,-2))
        change+=int((delta>1e-10).sum());distance+=float(delta.sum())
        for y0,t,i,c,u,b,h in zip(y[:126],*(g[k][:126]for k in METHODS),strict=True):
            for q,r in zip(y0,i,strict=True):
                pairs=[(j%2,j//2)for j in np.nonzero(q)[0]]
                expected=np.zeros(4)
                for x,z in itertools.product(pairs,repeat=2):expected[x[0]+2*z[1]]+=1/len(pairs)
                assert np.allclose(r,expected)
            assert np.array_equal(t,y0)
            assert not np.any(b[:,1:])and np.allclose(u.std(-1),0)
            assert np.allclose((h*y0)[y0.sum(-1)<4],0)
    assert num==54240 and change>0 and distance>0
    both=allocation([[1,0,0,1],[0,1,1,0]])
    assert np.allclose(both['C'],.5)and np.allclose(both['C'],both['I'])
    pos=allocation([[1,0,0,1],[1,0,0,1]])
    assert np.allclose(pos['C'],pos['T'])and not np.allclose(pos['C'],pos['I'])
    assert np.allclose(allocation([[1,0,0,0]])['C'],[[1,0,0,0]])
    return dict(batches=num,changed=change,distance=distance)
def run():
    sig=pins();x=check();assert sig==pins()
    print(x,'verified',put(RECORD,dict(properties=x,files=sig,job=os.environ['SLURM_JOB_ID'])),flush=True)
if __name__=='__main__':os.umask(0o077);run()

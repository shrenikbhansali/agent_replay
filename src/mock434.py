"""Synthetic harness rehearsal using only the authorized releases. Assignments and evaluation labels are entirely artificial."""
from order434 import make,PRIMARY
from rule423 import flatten,make as trainrule
from split432 import fixed,load,SEEDS,pairs,WAYS
from choose434 import prepare,route,key,RANKS
from grade434 import evaluate
from types import SimpleNamespace as NS
import numpy as np,time
def mock(k,w):
    b=load(k,w);I=pairs(b);P=[u for u in I if u in b.A];rng=np.random.default_rng(k)
    raw={}
    for f in ('f0','f1','full'):
        A,V=fixed(b,f)
        def scores():
            r=rng.integers(2,110,(len(V),2))
            return np.stack([-r*rng.exponential(.4,r.shape),r,4*r],axis=-1).tolist()
        raw[f]={'ids':V,'score':{v:{k:scores()for k in 'DMX'}for v in 'BDM'}}
    r=trainrule(b,*flatten(raw,I,P))
    z=make(b,r,raw)
    n=3605;pos=np.array([u in b.A for u in I[:n]])
    E=~pos if w=='all'else (~pos & (rng.random(n)<.7))
    votes=rng.integers(-1,2,size=int(E.sum()))
    delayed=np.zeros(n,bool);delayed[E]=votes<0
    g=NS(s='7',k=k,w=w,n=n,b=b,r=r,eligible=E,votes=votes,T=delayed,L=[])
    Y={u:([0]*len(b.ms[u]['pair']))for u in b.ids}
    for u,v in Y.items():
        if v and rng.random()<.7:v[int(rng.integers(0,len(v)))]=1
    dec={};tic=time.monotonic()
    for rank in RANKS:
        v=z['panels'][rank]
        for m in (['line','flat','group_line','group_flat','bonf']if rank==PRIMARY else ['line','flat']):
            dec[key(rank,m)]=route(v,g,m)
    rows,p,F=evaluate(g,z,dec,Y)
    assert len(rows)==2*len(RANKS)+3
    assert len(F)==1+len(RANKS)+2*len(rows)
    print('synthetic',w,len(I),len(rows),len(p),len(F),round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':
    for w in WAYS:mock(SEEDS[0],w)
    print('OK')


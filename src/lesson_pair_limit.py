"""Construct and certify optimal order pairs for a distinct singleton hit and a fixed two-item goal."""
import json
from fractions import Fraction as Q
import numpy as np
from math import comb
from lesson_flow import topology,flat,margins,layer
from lesson_twin import verify
from lesson_degree import DEST
A,B,C,D,E,F=range(6)
DPLUS=[(A,D),(B,B),(B,C),(C,F),(D,E),(E,E)]
DMINUS=[(A,B),(B,E),(B,E),(C,C),(D,D),(E,F)]
def schedule(n,ranks):
    m=n-4
    assert m>=1
    if ranks:return [1.]*m
    def bound(t):
        h=m+2-2*t-Q(2,2**t)
        return h/(2*h+2+Q(2,2**t))
    u=max(range((m-1)//2+1),key=bound)
    return [min(1.,2.**(min(i,m-1-i)-u))for i in range(m)]
def masses(n,d,ranks):
    m=n-4
    if ranks:
        assert all(t==1 for t in d)
        return [2*m,2,2,2,2,0]
    s=sum(d);b=max(d)
    l=max(2*v-ps for v,ps in zip(d,np.cumsum(d)))
    r=max(2*v-ps for v,ps in zip(d[::-1],np.cumsum(d[::-1])))
    assert l==r
    return [s,s+r,b,b,l,0]
def change(n,x,t,ranks,positive):
    flow=np.zeros((6,6))
    for i,j in (DPLUS if positive else DMINUS):flow[i,j]+=t
    if ranks:
        flow[A,B]+=1
        flow[E,F]+=1
    flow+=np.diag(np.asarray(x)-flow.sum(1))
    assert flow.min()>=0
    return flow
def types(masks):
    return 3*(masks&1)+((masks>>1)&1)+((masks>>2)&1)
def lift(n,ranks,positive):
    sched=schedule(n,ranks)
    z=np.array(masses(n,sched,ranks),float)
    unit=1./z.sum()
    v=types(topology(n)[0])
    f=np.zeros_like(flat(n))
    for h,t in enumerate(sched):
        k=h+2
        x=change(n,z,t,ranks,positive)
        u,a,w,*_=layer(n,k)
        by=v[u]*6+v[w]
        edges=np.bincount(by,minlength=36)
        assert np.all(x.ravel()[edges==0]==0)
        f[u,a]=x.ravel()[by]*unit/edges[by]
        z=x.sum(0)
    for k in (1,0):
        u,a,w,*_=layer(n,k)
        f[u,a]=f.sum(1)[w]/(k+1)
    for k in (n-2,n-1):
        u,a,w,*_=layer(n,k)
        s,i,j,*_=layer(n,k-1)
        incoming=np.bincount(j,weights=f[s,i],minlength=2**n)
        f[u,a]=incoming[u]/(n-k)
    margins(f)
    return f
def check(n,ranks):
    p,q=[lift(n,ranks,u)for u in (True,False)]
    assert np.allclose(margins(p),margins(q))
    if n<=9:verify(p,q)
    masks,bits,memb,d,s,a,t=topology(n)
    def terms(f):
        # Compute rank / first moment matrices from scratch and the chance of seeing both.
        M=np.zeros((n,n,n+1))
        for k in range(n):
            u,i,v,*_=layer(n,k)
            np.add.at(M[k],i,f[u,i,None]*np.c_[np.ones(len(v)),memb[v]])
        return M,float(np.sum(f[memb[:,1]&memb[:,2],0]))
    x,g=terms(p);y,h=terms(q)
    assert np.allclose(x,y)
    if ranks:assert np.allclose(x[:,:,0],1./n)
    if n<=9:
        lp=json.loads((DEST/'degree_lp.json').read_text())
        val,=[r['gap']for r in lp if r['n']==n and r['criterion']==('ranks'if ranks else 'free')]
        assert abs(val-(g-h))<1.e-8
    return dict(n=n,ranks=ranks,upper=g,lower=h,gap=g-h,moment_error=float(abs(x-y).max()))
def run():
    rows=[check(n,r)for n in range(5,14)for r in (True,False)]
    print('verified',len(rows),'max error',max(r['moment_error']for r in rows))
    print('free',[(r['n'],round(r['gap'],6))for r in rows if not r['ranks']])
    (DEST/'pair_gap261.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':run()

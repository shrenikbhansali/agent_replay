"""291. Exact masks for explicit binary plans, one action or learning after a ranked search."""
import itertools
import numpy as np
from functools import lru_cache
from dataclasses import dataclass
from graph_engine import Menu,planner,route_path
from teaching import select,violations

def bounds(entries,b):
    return np.full(len(entries),float(b))if np.isscalar(b)else np.array([b[e]for e in entries],float)

class Plans:
    def __init__(self,entries,plans):
        self.entries=tuple(entries)
        self.plans=tuple(sorted(tuple(sorted(s))for s in plans))
        assert self.plans and len(set(self.plans))==len(self.plans)
        self.at={k:j for j,k in enumerate(self.entries)}
        assert len(self.at)==len(self.entries)
        self.X=np.zeros((len(self.plans),len(self.entries)),float)
        for i,s in enumerate(self.plans):
            for e in s:self.X[i,self.at[e]]=1.
            assert sum(self.X[i])==len(s)
    def vec(self,table):
        return np.array([table[e]for e in self.entries],float)
    def rank(self,u,k=1):
        s=self.X@self.vec(u)
        return tuple(self.plans[j]for j in np.argsort(-s,kind='stable')[:k])
    def objective(self,u,k,r):
        # Exact signatures suffice, including for a transcript that accepts a lower-ranked offer.
        ranking=self.rank(u,k);val=self.vec(u)
        if r==0.:return ranking, None, None, None
        H=[];L=[];G=[]
        for s in ranking:
            i=self.plans.index(s)
            a=self.X-self.X[i]
            h=np.maximum(r+a@val,0.);h[i]=0.
            H.append(h);L.append(.5*h@h);G.append(h@a)
        return ranking, np.array(H), np.array(L), np.array(G)
    def marks(self,u,b,margin=.5,k=1,block=512,cushion=0.):
        """Two-stage pruning. For r=0,k>1 computes a sufficient, possibly nonminimal mask."""
        assert 1<=k<=len(self.plans)and margin>=0 and cushion>=0
        q=self.vec(u);w=bounds(self.entries,b)
        assert np.isfinite(q).all() and (w>0).all()
        val=self.X@q
        base=np.argsort(-val,kind='stable')[:k]
        # The K center winners alone may witness that a plan is out of reach.
        keep=np.full(len(val),-np.inf)
        weight=self.X@w
        for j in base:
            advantage=(val[j]-val)-(weight+weight[j]-2*(self.X@(self.X[j]*w)))
            if j==base[0]:keep=advantage
            else:keep=np.minimum(keep,advantage)
        idx=np.flatnonzero(keep<=margin+cushion)
        take=self.X[idx]
        a=val[idx];cost=weight[idx]
        assert len(idx)>=k
        out=np.full(len(val),np.inf)
        if len(idx)==k:
            out[idx]=-np.inf
        else:
            # Removing the candidate itself gives the strict cutoff valid for both r=0 and r>0.
            for lo in range(0,len(idx),block):
                ii=slice(lo,lo+block)
                row=take[ii]
                gap=a[None,:]-a[ii,None]-cost[ii,None]-cost[None,:]+2*(row*w)@take.T
                j=np.arange(len(row));gap[j,j+lo]=-np.inf
                out[idx[ii]]=-np.partition(-gap,k-1,axis=1)[:,k-1]
        ok=out<margin+cushion
        assert ok[base].all()
        flip=(self.X[ok]!=self.X[base[0]]).any(axis=0)
        return tuple(e for e,q in zip(self.entries,flip)if q),ok
    def query(self,u,b,margin=.5,k=1,cushion=0.):
        return self.marks(u,b,margin,k,cushion=cushion)[0]
    def robust(self,u,b,target,r,A=None,radius=0.,norm=2):
        """Fixed target with L2-ball edits by default. norm is the dual norm."""
        row=self.plans.index(target)
        delta=self.X-self.X[row]
        mask=(delta@self.vec(u)+r+np.abs(delta)@bounds(self.entries,b))
        if A is not None:mask+=radius*np.linalg.norm(delta@A,ord=norm,axis=1)
        return tuple(e for e,on in zip(self.entries,(delta[mask>0]!=0).any(axis=0))if on)
    def brute(self,u,b,r,k):
        # Reference on small cases, evaluating every favorable corner via sets, no prefilter.
        width=dict(zip(self.entries,bounds(self.entries,b)))
        possible=[]
        for z in self.plans:
            v={e:u[e]+width[e]*(1 if e in z else -1)for e in self.entries}
            target=sum(v[e]for e in z)
            above=sum(1 for s in self.plans if s!=z and sum(v[e]for e in s)-target>=r)
            if above<k:possible.append(z)
        return possible

@lru_cache(maxsize=16384)
def paths(nodes,allowed):
    A={i:tuple(j for j in nodes if j!=i and (i,j)in allowed)for i in nodes}
    links=[]
    def step(seq):
        if len(seq)==len(nodes):
            links.append(tuple(zip(seq,seq[1:])))
            return
        for j in A[seq[-1]]:
            if j not in seq:step(seq+(j,))
    for i in nodes:step((i,))
    return Plans(allowed,links)if links else None

@lru_cache(maxsize=64)
def names(n,k):
    entries=tuple((i,i)for i in range(n))
    return Plans(entries,itertools.combinations(entries,k))

def current(x,y):
    return {e:x[e]+y[e]for e in x}
def equal(left,right):
    if left[0]!=right[0]:return False
    if left[1]is None:return True
    return all(np.allclose(a,b,rtol=1.e-11,atol=1.e-11)for a,b in zip(left[1:],right[1:]))

def witnesses(f,u,b,r,k,rng):
    """Construct individually pivotal coordinates away from ties, with independent rank/hinge checks."""
    w=bounds(f.entries,b);q=f.vec(u);used=set()
    top=f.rank(u)[0]
    def corner(S):
        return w*(2*f.X[f.plans.index(S)]-1)
    def value(x):
        return dict(zip(f.entries,q+x))
    def check(S):
        extreme=corner(S)
        # Interior near the favorable corners, retaining the relevant property.
        z=extreme*(1.-1.e-5*rng.uniform(.5,1.5,len(w)))
        s=f.X@(q+z)
        assert min(np.diff(np.sort(s)),default=np.inf)>0.
        above=sum(s-s[f.plans.index(S)]>=r)-(r==0)
        assert above<k
        return z
    first=set(f.brute(u,b,0.,1))
    for v in f.brute(u,b,r,k):
        zz=check(v)
        for e in set(top)^set(v):
            if e in used:continue
            j=f.at[e]
            opp=next((s for s in first if (e in s)!=(e in top)),None)
            if opp is not None:
                a=check(top);d=check(opp)
                ins=f.X[:,j].astype(bool)
                def bias(x):
                    val=f.X@(q+x)
                    dif=max(val[ins])-max(val[~ins])
                    return dif if e in top else -dif
                assert bias(a)>0 and bias(d)<0
                for _ in range(64):
                    c=(a+d)*.5
                    if abs(bias(c))<min(w[j]-abs(c[j]),1.e-4)*.2:break
                    if bias(c)>0:a=c
                    else:d=c
                step=min((w[j]-abs(c[j]))*.5,1.e-4)
                a=c.copy();a[j]+=step
                d=c.copy();d[j]-=step
                assert np.all(np.abs(a)<w)and np.all(np.abs(d)<w)
                assert f.rank(value(a))[0]!=f.rank(value(d))[0]
            else:
                assert r>0.
                base=f.objective(value(zz),k,r)
                direction=1 if e in v else -1
                eps=min((w[j]-abs(zz[j]))*.5,min(np.diff(np.sort(f.X@(q+zz))))*.4)
                d=zz.copy();d[j]+=eps*direction
                assert np.all(np.abs(d)<w)
                trial=f.objective(value(d),k,r)
                assert base[0]==trial[0]and all(not np.array_equal(p,l)for p,l in zip(base[1:],trial[1:]))
            used.add(e)
    return used

def audit():
    rng=np.random.default_rng(291)
    runs=witness=basis=cases=robust=0
    for trial in range(90):
        n=int(rng.integers(2,8));entries=tuple(range(n))
        choices=[tuple(i for i in entries if (m>>i)&1)for m in range(2**n)]
        f=Plans(entries,[choices[i]for i in rng.choice(len(choices),size=int(rng.integers(1,min(30,len(choices))+1)),replace=False)])
        u={e:rng.integers(-6,7)/4 for e in entries}
        b={e:rng.integers(1,6)/4 for e in entries}
        for k in sorted({1,min(len(f.plans),2),min(len(f.plans),4),len(f.plans)}):
            for r in [0.,.125,.5,1.5]:
                Q,m=f.marks(u,b,r,k,block=3);calls=set(Q)
                ref=f.brute(u,b,r,k)
                assert [s for s,keep in zip(f.plans,m)if keep]==ref
                assert set(Q)==set.union(*(set(z)^set(ref[0])for z in ref))
                if r>0. or k==1:
                    witnesses_found=witnesses(f,u,b,r,k,rng)
                    assert witnesses_found==calls
                    witness+=len(calls)
                cases+=1
                for _ in range(4):
                    t={e:b[e]*rng.integers(-7,8)/8 for e in entries}
                    direct=f.objective(current(u,t),k,r)
                    masked=f.objective(current(u,{e:t[e]if e in calls else 0. for e in entries}),k,r)
                    assert equal(direct,masked)
                    runs+=1
        A=rng.integers(-3,4,size=(n,3))/4
        for target in f.plans[:3]:
            called=set(f.robust(u,b,target,.25,A,.5,norm=1))
            brute=set()
            for z in itertools.product([-.5,.5],repeat=3):
                v=dict(zip(entries,f.vec(u)+A@np.array(z)))
                for p in f.plans:
                    x=set(p)-set(target);y=set(target)-set(p)
                    if .25+sum(v[e]+b[e]for e in x)-sum(v[e]-b[e]for e in y)>0:brute|=x|y
            assert brute==called;robust+=1
    for n in range(2,6):
        for trial in range(20):
            for menu in (Menu(tuple(range(n+3)),n),Menu(tuple(e for e in itertools.permutations(range(n),2)if rng.random()<.5),n-1,True)):
                u={e:rng.integers(-7,8)/4 for e in menu.entries}
                if menu.first(u)is None:continue
                f=Plans(menu.entries,(s for s in itertools.combinations(menu.entries,menu.rank)if menu.valid(s)))
                for r in (0.,.25,1.):
                    assert f.query(u,.5,r)==select(menu,u,.5,r)
                    basis+=1
    print('verified',runs,'transcripts,',cases,'ranked masks,',witness,'pivotal coordinates,',robust,'regions,',basis,'matroid matches')
if __name__=='__main__':audit()


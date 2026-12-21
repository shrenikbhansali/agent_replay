"""Choose two matched programs jointly on the Boolean lattice. No permutation enumeration."""
import math
from functools import lru_cache
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix,csr_matrix,hstack,vstack,block_diag
from lesson_flow import topology,flat,margins,survival,additive,price,optimize,expected,probs

@lru_cache(None)
def graph(n):
    mask,bit,member,depth,s,a,t=topology(n)
    edge=np.arange(len(s))
    ones=np.ones(len(s))
    incoming=coo_matrix((ones,(t,edge)),shape=(len(mask),len(s))).tocsr()
    outgoing=coo_matrix((ones,(s,edge)),shape=(len(mask),len(s))).tocsr()
    H=(outgoing-incoming).tocsr()[:-1]
    C=outgoing[1:-1]
    A=vstack([block_diag((H,H)),hstack([C,-C])],format='csr')
    b=np.r_[1.,np.zeros(len(mask)-2),1.,np.zeros(len(mask)-2),np.zeros(len(mask)-2)]
    return A,b,outgoing,incoming

def live_from_hits(y):
    n=y.shape[1]
    mask,bit,*_=topology(n)
    return ((y@bit)[:,None]&mask[None,:])==0

def levels(y):
    n=y.shape[1]
    mask,bit,member,depth,s,a,t=topology(n)
    alive=live_from_hits(y).mean(0)
    return (depth[s][None,:]==np.arange(n)[:,None])*alive[s]

def check(f,g,n):
    d=margins(f)
    assert np.allclose(d,margins(g),rtol=0.,atol=2e-8)
    return d

def match(c,y=None,level='open',reference=None):
    """Pair maximizing the expected reward gap. Optional forecast constraints on current task."""
    n=c.shape[1]
    mask,bit,member,d,s,a,t=topology(n)
    assert c.shape==(1<<n,n)
    ref=flat(n)if reference is None else reference
    x=c[s,a]
    if level=='fixed':
        base=None if reference is None else ref
        return optimize(c,base),optimize(-c,base)
    A,b,row,col=graph(n)
    U=r=None
    if level!='open':
        L=levels(y)
        if level=='mean':L=L.sum(0,keepdims=True)
        elif level=='curve':L=L[1:]
        elif level=='samefirst':L=row[0:1].toarray()
        else:raise ValueError(level)
        r=L@ref[s,a]
        U=hstack((csr_matrix(L),csr_matrix(L.shape)),format='csr')
        if level=='samefirst':
            ix=(s==0)
            init=csr_matrix((np.ones(n),(a[ix],np.where(ix)[0])),shape=(n,len(s)))
            A=vstack([A,hstack((init,csr_matrix(init.shape)))],format='csr')
            b=np.r_[b,ref[0]]
    result=linprog(np.r_[-x,x],A_ub=U,b_ub=r,A_eq=A,b_eq=b,bounds=(0,None),method='highs',
             options=dict(primal_feasibility_tolerance=1.e-9,dual_feasibility_tolerance=1.e-9))
    if not result.success:raise ValueError(result.message)
    pair=[]
    for v in np.split(result.x,2):
        f=np.zeros_like(c,dtype=float)
        f[s,a]=np.maximum(v,0)
        pair.append(f)
    first,second=pair
    check(first,second,n)
    assert abs(expected(first,c)-expected(second,c)+result.fun)<1.e-7
    return first,second

def stamp(f):
    n=f.shape[1]
    mask,bit,member,d,s,a,t=topology(n)
    out=np.zeros((len(mask),n+1,n))
    for h in mask:
        ok=(s&h)==0
        np.add.at(out[h],(d[s[ok]]+1,a[ok]),f[s[ok],a[ok]])
    return out

def verify(f,g):
    """All 2^n deterministic success sets, each distance up to n. Also verifies the prefix marginals."""
    n=f.shape[1]
    check(f,g,n)
    A=stamp(f)
    B=stamp(g)
    assert np.max(abs((A-B).sum(-1)))<1e-8
    return float(np.max(abs((A-B).sum(-1))))

def terminal(f,hit,cap=None):
    """Enumerate true stopped edges for a given hit mask."""
    n=f.shape[1]
    mask,bit,member,d,s,a,t=topology(n)
    K=n if cap is None else cap
    ok=((s&hit)==0)&(d[s]<K)&(((t&hit)!=0)|(d[t]==K))
    v=f[s[ok],a[ok]]
    assert abs(v.sum()-1.)<1.e-8
    return s[ok],a[ok],d[t[ok]],v

def couple_order(f,hit,uniforms,cap=None):
    """Simulate one latent order through its stopping edge. Used only for paired experiment generation.
    The first uniform chooses length, the second chooses the edge, then we trace the conditional past.
    """
    n=f.shape[1]
    assert len(uniforms)>=n+1
    s,a,k,p=terminal(f,hit,cap)
    def draw(v,u):
        v=np.asarray(v,float)
        assert v.sum()>0 and 0<=u<1
        c=np.cumsum(v)
        return int(np.searchsorted(c,u*c[-1],side='right'))
    l=draw(np.bincount(k,weights=p),uniforms[0])
    j=draw(p*(k==l),uniforms[1])
    state=s[j]
    trail=[int(a[j])]
    for u in uniforms[2:l+1]:
        predecessors=np.where((state&(1<<np.arange(n)))>0)[0]
        v=f[state^(1<<predecessors),predecessors]
        last=int(predecessors[draw(v,u)])
        trail.append(last)
        state^=1<<last
    assert len(trail)==l and state==0
    return tuple(trail[::-1])


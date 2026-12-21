"""Search programs constrained by unordered prefix probabilities.

The input is a counterfactual table of prices, fixed before the first call to an
independent tool. The returned array f[S,a] is an unconditional edge probability
for each mask S and additional item a in the latent order (even after stopping).
"""
from functools import lru_cache
from itertools import permutations
import math
import numpy as np

@lru_cache(None)
def topology(n):
    assert 1<=n<=14
    masks=np.arange(1<<n,dtype=int)
    bit=1<<np.arange(n)
    member=(masks[:,None]&bit[None,:])>0
    level=member.sum(1)
    s,a=np.where(~member)
    t=s|bit[a]
    return masks,bit,member,level,s,a,t

@lru_cache(None)
def layer(n,k):
    masks,bit,member,depth,s,a,t=topology(n)
    z=depth[s]==k
    u,v,w=s[z],a[z],t[z]
    rows,i=np.unique(u,return_inverse=True)
    cols,j=np.unique(w,return_inverse=True)
    return u,v,w,rows,cols,i,j

def margins(f):
    n=f.shape[1]
    _,_,_,_,s,a,t=topology(n)
    x=f.sum(1)
    y=np.bincount(t,weights=f[s,a],minlength=1<<n)
    assert np.min(f)>=-1e-9 and abs(x[0]-1)<1e-8 and abs(y[-1]-1)<1e-8
    assert np.max(abs(x[1:-1]-y[1:-1]),initial=0)<1e-8 and abs(f.sum()-n)<1e-8
    x[-1]=1.
    return x

def pl(weight):
    """Reference prefix law from positive Plackett-Luce weights."""
    w=np.asarray(weight,dtype=float)
    n=len(w)
    remaining=~topology(n)[2]
    assert np.isfinite(w).all() and np.min(w)>0
    f=np.zeros_like(remaining,dtype=float)
    m=np.zeros(len(f))
    m[0]=1
    total=remaining@w
    for k in range(n):
        s,a,t,*_=layer(n,k)
        f[s,a]=m[s]*w[a]/total[s]
        np.add.at(m,t,f[s,a])
    return f

@lru_cache(None)
def flat(n):
    """Uniform enumeration. Do not mutate the cache."""
    f=pl(np.ones(n))
    f.setflags(write=False)
    return f

def order_flow(orders,weights=None):
    """Construct edge frequencies from an arbitrary mixture over full orders."""
    orders=list(orders)
    n=len(orders[0]);f=np.zeros_like(flat(n))
    if weights is None:weights=[1./len(orders)]*len(orders)
    assert len(orders)==len(weights)
    for order,w in zip(orders,weights):
        assert sorted(order)==list(range(n))and w>=0
        s=0
        for a in order:
            f[s,a]+=w
            s|=1<<a
    assert abs(sum(weights)-1.)<1e-9
    return f

def rotations(cycle):
    cycle=tuple(cycle)
    return [cycle[k:]+cycle[:k] for k in range(len(cycle))]

@lru_cache(None)
def assignment(n,k):
    u,v,w,rows,cols,i,j=layer(n,k)
    d=math.lcm(len(rows),len(cols))
    assert d<=400
    ll=np.repeat(np.arange(len(rows)),d//len(rows))
    rr=np.repeat(np.arange(len(cols)),d//len(cols))
    idx=np.full((len(rows),len(cols)),-1,dtype=int)
    idx[i,j]=np.arange(len(u))
    e=idx[ll[:,None],rr]
    return u,v,e,e<0,d

def optimize(prices,base=None,keep=0.,solver='auto'):
    """Exact discrete assignment for uniform laws, general transportation LP otherwise.

    Set keep to mix back the given reference. Positive values preserve logging support.
    """
    from scipy.optimize import linear_sum_assignment
    n=prices.shape[1]
    assert prices.shape==(1<<n,n) and np.isfinite(prices).all() and 0<=keep<=1
    easy=base is None and solver=='auto' and n<=8
    f=flat(n) if base is None else base
    out=f.copy()
    if easy:
        # Each node has a uniform marginal. Give copies of each endpoint one
        # unit of supply/demand at the least common denominator. Integrality
        # of bipartite flow permits an exact optimum on these copies.
        for k in range(1,n-1):
            u,v,e,invalid,d=assignment(n,k)
            vals=-prices[u,v][e]
            vals[invalid]=np.inf
            left,right=linear_sum_assignment(vals)
            out[u,v]=np.bincount(e[left,right],minlength=len(u))/d
    else:
        from scipy.optimize import linprog
        from scipy.sparse import coo_matrix
        m=margins(f)
        for k in range(1,n-1):
            u,v,w,rows,cols,i,j=layer(n,k)
            b=np.r_[m[rows],m[cols]]
            c=-prices[u,v].copy()
            A=coo_matrix((np.ones(2*len(u)),(np.r_[i,len(rows)+j],np.tile(np.arange(len(u)),2))),
                    shape=(len(b),len(u))).tocsr()
            q=linprog(c,A_eq=A,b_eq=b,method='highs',options=dict(primal_feasibility_tolerance=1e-10,
                      dual_feasibility_tolerance=1e-10))
            if not q.success:raise ValueError(q.message)
            out[u,v]=np.maximum(0.,q.x)
        assert abs(margins(out)-m).max()<1e-8
    if keep:out=(1-keep)*out+keep*f
    return out

def probs(f):
    denom=f.sum(1,keepdims=True)
    return np.divide(f,denom,out=np.zeros_like(f),where=denom>0)
def sample(f,draws):
    """Supply n independent draws in [0,1), exogenous to the hidden replies."""
    n=f.shape[1]
    assert len(draws)>=n
    s=0;out=[]
    for u in draws[:n]:
        row=f[s].cumsum()
        a=int(np.searchsorted(row,u*row[-1],side='right'))
        assert 0<=a<n and not s&(1<<a) and f[s,a]>0
        s|=1<<a
        out.append(a)
    return tuple(out)

def exposure(f,hit,k=None):
    """Probability of actually inspecting each action under deterministic outcomes."""
    n=f.shape[1]
    m,_,_,depth,*_=topology(n)
    select=(depth<(n if k is None else k))&((m&hit)==0)
    return f[select].sum(0)
def survival(f,hit):
    n=f.shape[1]
    mask,_,_,depth,*_=topology(n)
    return np.bincount(depth,weights=margins(f)*((mask&hit)==0),minlength=n+1)
def additive(p,u,k=None):
    """Belief states, independent hits. Use *only estimates* of p and u in live code."""
    p=np.asarray(p,float)
    n=len(p)
    _,_,member,d,*_=topology(n)
    live=np.prod(np.where(member,1-p,1.),axis=1)
    if k is not None:live=live*(d<k)
    return live[:,None]*np.asarray(u,float)
def price(solved,values,k=None):
    """Arbitrary monotone predicates and set values, including the downstream learner."""
    n=len(solved).bit_length()-1
    mask,bit,_,d,s,a,t=topology(n)
    assert len(solved)==len(values)==len(mask) and np.all(solved[s]<=solved[t])
    live=~np.asarray(solved,bool)
    if k is not None:live&=d<k
    out=np.zeros_like(flat(n))
    out[s,a]=live[s]*(values[t]-values[s])
    return out
def expected(f,P):return float(np.sum(f*P))

"""Exact optimization for a correlated or signed payoff, conditional on singleton completion."""
import numpy as np

def centered(M):
    M=np.asarray(M,float)
    assert M.ndim==2 and M.shape[0]==M.shape[1]>0 and np.isfinite(M).all()
    A=M.T-M
    d=A.mean(1)
    return A-d[:,None]+d[None,:]

def sum_order(W,pi):
    return float(np.triu(W[np.ix_(pi,pi)],1).sum())

def general_cycle(M):
    """One vertex is fixed first by cyclic invariance. Costs O(n 2^(n-1)) time and space."""
    W=centered(M)
    n=len(W)
    if n==1:return np.array([0],int),0.
    assert n<=21,'use a ranking approximation for larger catalogs'
    m=1<<(n-1)
    # sums[S,j] = score added by making j last in S. W_jj is zero.
    sums=np.zeros((m,n-1))
    for j in range(n-1):
        k=1<<j
        sums[k:2*k]=sums[:k]+W[j+1,1:]
    last=np.zeros(m,int)
    v=np.zeros(m)
    for s in range(1,m):
        b=s
        val=-np.inf
        while b:
            x=b&-b
            i=x.bit_length()-1
            temp=v[s^x]+sums[s,i]
            if temp>val:val=temp;last[s]=i
            b^=x
        v[s]=val
    pi=np.empty(n,int)
    pi[0]=0
    mask=m-1
    for i in range(n-1,0,-1):
        pi[i]=last[mask]+1
        mask^=1<<last[mask]
    assert abs(v[-1]-sum_order(W,pi))<1e-8
    return pi,float(v[-1])

def visible(i,j,pi):
    r=np.argsort(pi)
    return 1.-((r[i]-r[j])%len(pi))/len(pi)

def weight(M,pi):
    return float(np.sum(M*visible(*np.indices(M.shape),pi)))

def fallback(pi,i,j,priority,budget):
    """Conditional on the two locations, return success averaged over starts, plus actual outcomes by length."""
    n=len(pi)
    assert sorted(pi)==sorted(priority)==list(range(n))and 0<=budget<=n
    result=np.empty(n,int)
    for k in range(n):
        order=np.roll(pi,-k)
        end=list(order).index(i)+1
        seen=set(order[:end])
        for t in [a for a in priority if a not in seen][:budget]:
            if j in seen:break
            seen.add(t)
        result[end-1]=j in seen
    return float(result.mean()),result

def capacity_witness(n,i,j,priority,budget):
    assert i!=j
    rest=[v for v in priority if v!=i and v!=j]
    low=np.array([i,j]+rest)
    high=low[::-1]
    h=sum(v!=i for v in priority[:list(priority).index(j)])
    return high,low,(max(n-budget-2,0)/n if h>=budget else 0.)


"""386. Service cost for nested and separate archives, and exact distance on a fixed block."""
import agent_signals
from scipy.stats import binom,hypergeom
import numpy as np,math
def expected_cap(n,a,b):
    if n==0 or b==0:return 0.
    if n<=b:return n*a
    return n*a*binom.cdf(b-1,n-1,a)+b*binom.sf(b,n,a)
def minimax(T,k,a,B,nested):
    assert 0<a<=1/k+1.e-10 and B>=1 and k>=2
    return (k-1)*(expected_cap(T,a,B)if nested else T*a)
def distance(C,E,alpha,B,M):
    """Columns are probability of any difference, expected extra entries and expected memory size without nesting.
    Nesting takes the same first M eligible items, restricted to the first B offered tasks.
    """
    assert 0<=E<=C and 0<=alpha<=1 and B>=0 and M>=0
    C,E,B,M=map(int,(C,E,B,M))
    target=expected_cap(E,alpha,M)
    if C<=B or E==0 or M==0 or alpha==0:return 0.,0.,target
    # Only the number of offered tasks matters. Conditional on that total, they are an ordered uniform sample.
    stops=np.arange(B+1,C+1)
    pr=binom.pmf(stops,C,alpha)
    z=np.arange(max(0,B-(C-E)),min(E,B,M-1)+1)
    if not len(z):return 0.,0.,target
    w=hypergeom.pmf(z,C,E,B)
    # Probabilities that at least one remaining target was offered after the first B.
    miss=hypergeom.sf(0,C-B,(E-z)[None,:],(stops-B)[:,None])
    tv=pr@miss@w
    # Identity E[min(M,K_N)] - E[min(M,K_min(N,B))]. Truncation above B only.
    # For a uniform prefix of size l, E[min(M,K_l)] = M - sum_{x<M}(M-x)P(K_l=x).
    ok=np.arange(min(E,M-1)+1)
    deficit=hypergeom.pmf(ok[None,:],C,E,stops[:,None])@(M-ok)
    gap=pr@(w@(M-z)-deficit)
    assert -1.e-7<=tv<=1+1.e-7 and tv-1.e-6<=gap<=min(target,tv*M)+1.e-6,(C,E,alpha,B,M,gap,target,tv)
    return float(np.clip(tv,0,1)),float(np.clip(gap,0,target)),float(target)
def simple(C,E,alpha,B,M):
    """Equivalent sum using total eligible and other offer counts, for independent small-scale checks."""
    d=0;h=0;total=0
    def c(n,j):return math.comb(n,j)if 0<=j<=n else 0
    def p(n,j):return c(n,j)*alpha**j*(1-alpha)**(n-j)
    for a in range(E+1):
        for b in range(C-E+1):
            v=p(E,a)*p(C-E,b)
            m=min(B,a+b)
            for z in range(min(a,m)+1):
                q=v*c(a,z)*c(b,m-z)/c(a+b,m)
                d+=q*int(z<min(M,a));h+=q*(min(M,a)-min(M,z));total+=q*min(M,a)
    return d,h,total

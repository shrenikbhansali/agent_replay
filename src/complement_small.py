"""Exact low-count nonhit risk and the cost of omitting the last calls.
Independent enumeration by splitting the random order into fixed blocks.
"""
from fractions import Fraction as F
import math
from functools import lru_cache
import stopped_audit as reg
import stats_io as io
n=50000

@lru_cache(None)
def prob(n,m,s):
    z=math.comb(n,m)
    return [(j,F(math.comb(s,j)*math.comb(n-s,m-j),z))for j in range(max(0,m-(n-s)),1+min(m,s))]

def measure(m):
    p=16384
    assert m<64 # then the last prefix is the effective pilot
    l=n-m
    def cost(q,k):
        assert k>0
        return (n-q)**2*F(l-k,k*(l-1))
    ref=amount=0
    for c in range(m+1):
        for r in range(3):
            s=n-2*c-r
            if s-c>l:continue
            w=dict(prob(n,m,s)).get(c,F(0))
            if r:w*=F(m-c,n-s)
            ref+=w*cost(F(n*c,s),s-c);amount+=w
    assert amount==1
    before=after=mass=0
    for H,w in prob(n,m,p):
        L=reg.length(p,H)
        for b,u in prob(n-p,m-H,n-p-L):
            c=H+b
            h=reg.reserve(L,c)
            for a,v in prob(L,m-c,L-h):
                C=c+a;J=min(h//2,C)
                q=F(*reg.total(p,H,L,c,h,C))
                k=n-h-C
                before+=w*u*v*cost(q,k)
                for ex,t in prob(h,m-C,h-2*J):
                    after+=w*u*v*t*cost(q,k+h-2*J-ex)
                    mass+=w*u*v*t
    assert mass==1 and after<=before and after<=ref*F(1026851,1000000)
    return dict(m=m,quota=ref,unspent=before,spent=after,ref=float(ref),before=float(before),
                after=float(after),ratio_before=float(before/ref)if ref else '',ratio_after=float(after/ref)if ref else '')
if __name__=='__main__':
    out=[]
    for m in [0,1,2,3,4,5,8,12,16,24,32]:
        row=measure(m)
        print(m,row['ref'],row['before'],row['after'],row['ratio_before'],row['ratio_after'])
        out.append(row)
    io.write('assist/small_nonhits.csv',out)

"""Exact local costs of rejecting a wrong action after two or more histories become indistinguishable."""
from itertools import product,combinations
from functools import lru_cache
from fractions import Fraction
from math import comb
import numpy as np
from collections import Counter

@lru_cache(None)
def mass(m):
    # Sum of correct decisions over m latent preferences, averaged over a fresh iid ternary board.
    if m==0:return Fraction(0)
    return Fraction(sum(max(Counter(t).values())for t in product(range(3),repeat=m)),3**m)
def correct(m,q,miss):
    if miss<0:return 0
    return min(m,sum(comb(q,j)for j in range(min(miss,q)+1)))
def certain(m,q):
    assert m<=2**q
    z=0
    for j in range(q+1):
        take=min(comb(q,j),m)
        z+=j*take;m-=take
    assert not m
    return z

@lru_cache(None)
def dp(m,q,objective,b=0):
    if objective=='exact'and b<0:return 0
    if m==0:return 0
    if q==0:
        if objective=='exact':return 1
        if objective=='price':return 0 if m==1 else np.inf
        assert objective=='action'
        return mass(m)
    # x alternatives would reject the tested response. All binary partitions are realizable.
    values=[dp(x,q-1,objective,b-1)+dp(m-x,q-1,objective,b)+(x if objective=='price'else 0)for x in range(m+1)]
    return min(values)if objective=='price'else max(values)

def panel(m):
    out={'size':m}
    for q in (0,1,2,3):
        out['action'+str(q)]=float(dp(m,q,'action')/m)
        out['key'+str(q)]=correct(m,q,q)/m
        out['one_error'+str(q)]=correct(m,q,1)/m
        if q>=2:out['mistakes'+str(q)]=certain(m,q)/m
    return out
def check():
    for m in range(1,5):
        for q in range(5):
            for b in range(q+1):
                assert dp(m,q,'exact',b)==correct(m,q,b)
            if m<=2**q:assert dp(m,q,'price')==certain(m,q)
            else:assert np.isinf(dp(m,q,'price'))
            hold=dp(m,q,'action')
            if q>=2:assert hold==m
            if q==1:
                # Exhaust every legal menu and proposal.
                values=[]
                for x in product(range(3),repeat=m):
                    for a in range(3):
                        t=x.count(a);values.append(mass(t)+mass(m-t))
                assert hold==max(values)
        for ix in combinations(range(4),m):
            total=sum(max(Counter(z[i]for i in ix).values())for z in product(range(3),repeat=4))
            assert Fraction(total,81)==mass(m)
        print(panel(m))
    assert mass(4)==Fraction(64,27)
    assert dp(4,1,'action')==Fraction(26,9)
    assert (certain(4,2),certain(4,3))==(4,3)
if __name__=='__main__':check()

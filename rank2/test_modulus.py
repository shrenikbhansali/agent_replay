"""Exhaustive edit and utility checks at m=2 plus larger grade-word checks."""
from itertools import combinations,permutations,product
from math import comb
import unittest


def comparison(y,rank):
    n=len(y)//2
    a=[i for i,x in enumerate(y) if x]
    b=[i for i,x in enumerate(y) if not x]
    return tuple(sum(rank[i]<rank[j] for i,j in zip(a,order)) for order in permutations(b))
def utility(y,k):
    t=len(y)
    return sum(v*comb(t-i-1,k-1) for i,v in enumerate(y))
def bound(t,k):
    return comb(t-1,k-1)-comb(t//2-1,k-1)-comb(t//2,k-1)
def lcs(a,b):
    # A fixed strictly ordered list can keep an increasing subsequence of values.
    return max(len(ss) for r in range(len(a)+1) for ss in combinations(range(len(a)),r)
               if all((a[i]<a[j])==(b[i]<b[j]) for i,j in combinations(ss,2)))
class Modulus(unittest.TestCase):
    def test_two_rows(self):
        y=(1,1,0,0);t=len(y)
        items=set()
        for p,q in product(permutations(range(t)),repeat=2):
            diff=tuple(b-a for a,b in zip(comparison(y,p),comparison(y,q)))
            if len(set(diff))>1:continue
            a=tuple(y[p.index(i)] for i in range(t))
            b=tuple(y[q.index(i)] for i in range(t))
            h=t-lcs(p,q)
            items.add((h,diff[0],tuple(utility(b,k)-utility(a,k) for k in range(2,t+1))))
        for (h,x,g),(j,z,f) in product(items,repeat=2):
            if x+z:continue
            for k,(a,b) in enumerate(zip(g,f),2):
                assert abs(a+b)<=((h+j)//2)*bound(t,k)
    def test_bound(self):
        for m in range(2,9):
            t=2*m
            a,b='0'*m+'1'*m,'1'*m+'0'*m
            s=[tuple(map(int,y)) for y in [a,a[-1]+a[:-1],b,b[1:]+b[0]]]
            for k in range(2,t+1):
                w,x,y,z=[utility(r,k) for r in s]
                assert x+z-w-y==bound(t,k)
    def test_multiplicity(self):
        # Enumerate all slot orders with a fixed starting grade word, m=3.
        t=6
        for positions in combinations(range(t),3):
            y=tuple(int(i in positions) for i in range(t))
            origin=tuple(range(t));p=comparison(y,origin)
            for q in permutations(range(t)):
                change={r-s for r,s in zip(comparison(y,q),p)}
                if len(change)>1:continue
                new=tuple(y[q.index(i)] for i in range(t))
                h=t-lcs(origin,q)
                assert any(y[i:]+y[:i]==new and min(i,t-i)<=h for i in range(t))

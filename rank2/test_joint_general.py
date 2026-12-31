"""Exhaustive small examples of the two independent rankings and residue test."""
from itertools import combinations, permutations, product
from collections import Counter
from math import comb,gcd
from fractions import Fraction as F
import unittest
import numpy as np
from rank2.joint_result import required

def accuracy(order,k,p):
    return sum(comb(2*p-i-1,k-1) for i,j in enumerate(order) if j<p)

def score_map(order,start,top):
    v={x:start-i for i,x in enumerate(order)}
    if top:
        v[order[0]],v[order[1]]=100,99
    else:
        v[order[-2]],v[order[-1]]=-99,-100
    return v

def instance(p,j):
    focal=[j]+[i+p for i in range(p) if i!=j]+[i for i in range(p) if i!=j]+[j+p]
    comp=[z for i in range(p) for z in (i,i+p)]
    u,v=score_map(focal,3*p,True),score_map(comp,3*p,False)
    a,b=u.copy(),v.copy()
    for i,k in zip(focal[:2],comp[-2:]):
        a[i],b[k]=b[k],a[i]
    return u,v,a,b

class Both(unittest.TestCase):
    def test_swaps(self):
        for p in range(3,8):
            for j in range(p-1):
                u,v,a,b=instance(p,j)
                self.assertEqual(Counter((i<p,x) for d in (u,v) for i,x in d.items()),
                                 Counter((i<p,x) for d in (a,b) for i,x in d.items()))
                def grade(x,k):return accuracy(sorted(x,key=x.get,reverse=True),k,p)
                for k in range(1,2*p+1):
                    self.assertEqual(grade(v,k),grade(b,k))
                    f=lambda i:comb(2*p-i,k-1)
                    expected=f(1)-f(p-1)-f(p)+f(2*p-2)
                    self.assertEqual(grade(u,k)-grade(a,k),expected)
                    self.assertEqual(expected>0,k>=3)
                for perm in permutations(range(p)):
                    points=lambda d:sum(d[i]>d[r+p] for i,r in enumerate(perm))
                    self.assertEqual(points(u),1+int(perm[j]!=j))
                    self.assertEqual(points(u),points(a))
                    self.assertEqual(points(v),points(b))
    def test_any_subset(self):
        for j in range(2,9):
            for flags in product((0,1),repeat=j):
                idx=[i for i,x in enumerate(flags) if x]+[j]
                d=dict(zip(idx,idx[1:]+idx[:1]))
                self.assertEqual(tuple(int(d.get(i,i)!=i) for i in range(j)),flags)
    def test_residues(self):
        for t in range(2,11):
            for p in range(1,t):
                m=t//gcd(p,t);diff=[]
                for I in combinations(range(t),p):
                    a=np.array([int(i in I) for i in range(t)])
                    for i in range(1,t):
                        if a[:i].sum()*t==p*i:
                            d=a-np.roll(a,-i)
                            self.assertFalse(d.reshape(-1,m).sum(0).any())
                            self.assertEqual(sum(d*np.arange(t)),0)
                            diff.append(d)
                rank=np.linalg.matrix_rank(diff) if diff else 0
                self.assertEqual(rank,max(t-m-1,0))
    def test_integer_lower_bound(self):
        base=list(map(F,['5/2','1/2','4','3']))
        for order in permutations(range(4)):
            for gap in (F(0),F(2),F('3/2')):
                r=required(base,order,gap)
                self.assertEqual(r[0],base[order[0]])
                self.assertTrue(all(r[i]>r[i-1] for i in range(1,4)))
                self.assertGreaterEqual(r[-1]-r[-2],gap)
                for i in range(1,4):
                    self.assertTrue(r[i]-1<=r[i-1] or (i==3 and r[i]-1<r[i-1]+gap))

if __name__=='__main__':unittest.main()

import unittest
from fractions import Fraction
from itertools import combinations,product,permutations
from math import comb
from rank2.identified import counts,wins,endpoints,envelope,outside

def words(t,p):
    for inds in combinations(range(t),p):
        yield tuple(int(i in inds) for i in range(t))

def sums(panel):
    return tuple(map(sum,zip(*map(counts,panel))))

class Identification(unittest.TestCase):
    def test_upper_and_lower(self):
        for t in range(2,8):
            for p in range(1,t):
                n=t-p
                r=3 if t<6 else 2
                d={}
                for z in product(words(t,p),repeat=r):
                    c=sum(map(wins,z))
                    d.setdefault(c,[]).append(sums(z))
                self.assertEqual(set(d),set(range(p*n*r+1)))
                for c,v in d.items():
                    low,high=endpoints(p,n,r,c)
                    self.assertEqual(sums(low),tuple(map(min,zip(*v))))
                    self.assertEqual(sums(high),tuple(map(max,zip(*v))))
                    for k,(a,b) in enumerate(zip(sums(low),sums(high)),start=1):
                        l,u=envelope(p,n,Fraction(c,r*p*n),k)
                        den=comb(t,k)*r
                        self.assertTrue(l*den<=a<=b<=u*den)
                        if c%p==c%n==0:
                            self.assertEqual((l*den,u*den),(a,b))
                            for row in low+high:
                                changes=sum(x!=y for x,y in zip(row,row[1:]))
                                self.assertLessEqual(changes,2)
    def test_isolate(self):
        for t in range(3,11):
            for p in range(1,t):
                for k in range(3,t+1):
                    z=[0]*t
                    w=0
                    length=0
                    for m,a,b in outside(p,t-p,k):
                        self.assertEqual(sorted(a),list(range(t)))
                        self.assertTrue(a[1:]==b[:-1] or a[:-1]==b[1:])
                        x,y=[tuple(int(v<p) for v in row) for row in (a,b)]
                        length+=m
                        w+=m*(wins(y)-wins(x))
                        z=[old+m*(after-before) for old,before,after in zip(z,counts(x),counts(y))]
                    self.assertEqual(z,[int(i==k) for i in range(1,t+1)])
                    self.assertEqual(w,0)
                    self.assertEqual(length,2**(k-2))
    def test_matching(self):
        for m in range(2,5):
            files=list(permutations(range(m,2*m)))
            def total(a,match):
                return sum(a.index(i)<a.index(j) for i,j in enumerate(match))
            for k in range(3,2*m+1):
                change=0
                for copies,a,b in outside(m,m,k):
                    d={total(b,f)-total(a,f) for f in files}
                    self.assertEqual(len(d),1)
                    change+=copies*d.pop()
                self.assertEqual(change,0)

if __name__=='__main__':unittest.main()

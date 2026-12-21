"""Direct enumeration of all ordered tables and possible final calls."""
from itertools import combinations,product
import collections,math,unittest
import numpy as np
from test_batches import Order,hyper
import sentinel as alg
import sentinel_moments as calc
import batches as b


class Coin(Order):
    def __init__(self,where=0,rank=0):
        super().__init__(rank)
        self.where=where;self.length=1

    def integers(self,n):
        self.length=n
        return self.where


def ordered_sample(a,W,B):
    n=len(a);t=np.sum(a==1)
    def go(r):
        z=alg.audit(n,lambda i:a[i]>0,[lambda i:a[i]==2],r,B,[W])
        assert z.cost<=n and z.rounds<=B
        v=z.count[0]-t
        return np.array([v,v*v])
    trial=Coin();first=go(trial)
    res=first
    for i in range(trial.length):
        for j in range(trial.num):
            if i or j:res+=go(Coin(i,j))
    return res/(trial.length*trial.num)


def analytical(n,m,t,W,B):
    risk=np.zeros(2)
    if B==2:L=n
    else:L,d,alpha=b.three_parameters(n,W)
    for c0,p in hyper(n,m,n-L):
        h=b.two_parameters(n,W) if B==2 else int(b.three_reserve(W,L,d,alpha,c0))
        for f,q in hyper(L,m-c0,L-h):
            val,bias,extra=calc.mse(m,t,L,h,c0,f,W,B==2 or c0<d)
            risk+=p*q*np.array([bias.item(),val.item()])
    return risk


class Check(unittest.TestCase):
    def test_unbiased(self):
        count=0;worst=0.
        for n,W in [(3,1),(4,1),(5,1),(6,1),(7,1),(5,2),(6,2),(7,2),(7,3)]:
            for B in [2,3]:
                v=collections.defaultdict(list)
                for xyz in product(range(3),repeat=n):
                    count+=1
                    v[n-xyz.count(0),xyz.count(1)].append(ordered_sample(np.array(xyz),W,B))
                for (m,t),group in v.items():
                    direct=np.mean(group,axis=0)
                    analytic=analytical(n,m,t,W,B)
                    worst=max(worst,max(abs(analytic-direct)),abs(direct[0]))
                    self.assertLess(worst,2.e-12,(n,W,B,m,t,direct,analytic))
        print('All ordered examples',count,'max error',worst)

    def test_sentinel(self):
        # s=2, h=2, W=1, n=4, m=1, f(a)=(1-a)_+
        # Naively selecting f(A) extras has expected hits .25, yet
        # E[A/s * f(A-1)] = .25. m=2 is the first revealing case.
        wrong=0.;right=0.
        for hits in combinations(range(4),2):
            a=sum(i<2 for i in hits)
            center=a/2*max(0,2-a)
            wrong+=int(a==0 and 2 in hits)-center
            for i in [0,1]:
                right+=(int(a-int(i in hits)==0 and 2 in hits)-center)/2
        self.assertEqual(right,0)
        self.assertNotEqual(wrong,0)
        print('Omitting leave-one-out draw shifts count by',wrong/12)

    def test_parallel(self):
        rng=np.random.default_rng(874)
        for W in [1,2,20]:
            for n in [3*W+1,1319,70000]:
                for m in [0,1,15,n//2,n]:
                    if m<=n:
                        t=np.array([m//2,m])
                        for vals in calc.sample(rng,n,m,t,W,65536).values():
                            z=vals['bias']
                            self.assertTrue((np.abs(z.mean(axis=0))<=6*z.std(axis=0)/256+1.e-10).all())
                            self.assertTrue((vals['mse']>=-1.e-8).all())
                            self.assertTrue((vals['Y']+W*vals['J']<=n+1.e-9).all())


if __name__=='__main__':unittest.main()

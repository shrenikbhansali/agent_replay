"""Exact comparisons for the estimator in note 90, every mark placement."""
import unittest
import itertools
import math
import numpy as np
from test_batches import Order
from insertion import Design,original,audit
from insertion_risk import data
import panel_fifty as pf


def ordered(d):
    count={}
    methods=('original','symmetric','insertion','plugin','raw_insertion')
    n=d.n
    for row in itertools.product(range(3),repeat=n):
        y=np.array(row)>0
        x=np.array(row)==2
        m=int(y.sum());t=m-int(x.sum())
        def run(rng):
            return audit(d,lambda ids:y[ids],[lambda ids:x[ids]],rng)
        rng=Order()
        ans=run(rng)
        one=count.setdefault((m,t),[np.zeros(5),np.zeros(5),0])
        for rank in range(rng.num):
            v=ans if rank==0 else run(Order(rank))
            assert v.rounds<=4 and v.cost<=n
            vals=np.array([v.orders[name][0]-t for name in methods])
            one[0]+=vals/rng.num;one[1]+=vals**2/rng.num
        one[2]+=1
    examples=[]
    for (m,t),(e,e2,den) in count.items():
        assert den==math.comb(n,m)*math.comb(m,t)
        bias=e/den;loss=e2/den
        a=data(d,n,m,[t])
        for j,z in enumerate(a):
            assert methods[j]==z['method']
            assert abs(n*z['bias']-bias[j])<2.e-11,(d.name,m,t,z,bias)
            assert abs(n*n*z['mse']-loss[j])<2.e-10,(d.name,m,t,z,loss)
        assert abs(bias[-1])<2.e-11
        assert loss[1]<=loss[0]+2.e-10 and loss[2]<=loss[-1]+2.e-10
        examples.append((abs(bias[3]),m,t,bias[3],loss[2]-loss[0]))
    print('checked',d.name,3**n,'max plug-in bias',max(examples),'largest insertion penalty',max(x[-1] for x in examples))
    return examples


class Insertion(unittest.TestCase):
    def test_all(self):
        tests=[Design(7,1,0,lambda _:4,lambda l,c:min(c+1,l-1),'no_pilot'),
               Design(7,1,2,lambda H:[2,4,5][H],lambda l,c:1+(c%2)*(l-2),'nonmonotone'),
               Design(8,2,2,lambda H:3 if H==0 else 5,lambda l,c:2 if c<2 or l==3 else 4,'paired'),
               Design(6,2,1,lambda H:5,lambda l,c:2 if c==0 else 4,'dense')]
        values=[r for d in tests for r in ordered(d)]
        self.assertGreater(max(r[0] for r in values),.05)

    def test_same_samples(self):
        for m in [0,1,2,44,350,1010,1900,2150,14548,43856,50000]:
            y=np.arange(original.n)<m
            x=np.arange(original.n)%4==0
            d=np.arange(original.n)%2==1
            def run(f):
                return f(lambda k:y[k],[lambda k:x[k],lambda k:d[k]],np.random.default_rng([90045,m]))
            a=run(lambda *args:audit(original,*args))
            b=run(pf.audit)
            self.assertEqual(a.cost,b.cost)
            self.assertEqual(a.rounds,b.rounds)
            np.testing.assert_allclose(a.orders['original'],b.count,rtol=1.e-14,atol=1.e-12)


if __name__=='__main__':unittest.main()

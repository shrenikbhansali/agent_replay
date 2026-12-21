"""One-switch request accounting and variance tests separate from prompts."""
import math,itertools,unittest,collections
import numpy as np
from test_batches import Order
import switch as sw
import switch_moments as sm
import batch_moments as bm
import dense
import audit_ci


class SwitchTests(unittest.TestCase):
    def test_saddle(self):
        for W in (1,2,3,20,100,10000):
            x=np.r_[1.e-7,1.e-4,np.linspace(.01,.5,17)]
            slope=sw.slope(W*x,x)
            for e,r in zip(x,slope):
                a,z,_,_=dense.saddle(W,e)
                self.assertAlmostEqual(float(r),z/a,places=11)

    def test_variance_kernel(self):
        rng=np.random.default_rng(852)
        for m in [1,2,3,11,1000,100000]:
            L=rng.integers(max(m,2),2*m+3,size=5000)
            c=rng.integers(0,m+1,size=len(L))
            h=rng.integers(1,L)
            a=rng.hypergeometric(m-c,L-m+c,L-h)
            j=np.minimum(a+c,rng.integers(1,m+2,size=len(L)))
            p,q=sm.kernel(m,L,h,c,a,j)
            # Include large ratios, severe binary imbalance and equality.
            for t in [0,1,m//2,m]:
                v=sm.evaluate(m,t,p,q)
                self.assertGreaterEqual(v.min(),0.)
                if m<=1000:
                    val=bm.sparse_mse(m,[t],L,h,c,a,j)[:,0]
                    np.testing.assert_allclose(v,val,rtol=2.e-10,atol=2.e-8)
        for m in range(1,45):
            for _ in range(3):
                p,q=rng.uniform(0,5,2)
                i,v=sm.worst(m,p,q)
                self.assertAlmostEqual(v,max(sm.evaluate(m,t,p,q) for t in range(m+1)))

    def test_allocation_and_intervals(self):
        rng=np.random.default_rng(873)
        for W in [2,3,7,20]:
            for N in [3,16,50,300,2000]:
                n=N*W+1
                for rate in [0.,1./n,.02,.1,.5,1.]:
                    y=rng.random(n)<rate
                    x=rng.integers(0,2,(2,n))
                    seed=int(rng.integers(2**31))
                    for simple in [False,True]:
                        trace=[];reviewed=False
                        gen=sw.requests(n,[1,W-1],np.random.default_rng(seed),simple)
                        try:
                            req=next(gen)
                            while True:
                                self.assertFalse(reviewed)
                                if len(req.previous):
                                    reviewed=True
                                    self.assertTrue(y[req.previous].all())
                                self.assertFalse(len(req.previous) and len(req.current))
                                Y=y[req.current];X=x[:,req.previous]
                                trace.append((req,Y,X))
                                req=gen.send((Y,X))
                        except StopIteration as stop:res=stop.value
                        self.assertEqual(len(trace),res.rounds)
                        self.assertLessEqual(res.rounds,4)
                        self.assertLessEqual(res.cost,n)
                        rows=np.concatenate([q.current for q,*_ in trace])
                        self.assertEqual(len(rows),len(set(rows.tolist())))
                        alt=sw.audit(n,lambda ids:y[ids],[lambda ids:x[0,ids]],np.random.default_rng(seed),[W],simple)
                        self.assertEqual(res.cost,alt.cost)
                        self.assertAlmostEqual(res.count[0],alt.count[0],places=7)
                        if N>=16:
                            lo,hi=audit_ci.bands(n,trace,'four-sparse').T
                            self.assertTrue(np.all(lo<=hi))

    def test_ordered(self):
        # Enumerate all ordered arrays up to m=3 at an actual feasibility
        # threshold, using W=2 priced as a pair of predecessors.
        n=32;W=2
        good=collections.defaultdict(list)
        for m in range(4):
            for ix in itertools.combinations(range(n),m):
                y=np.zeros(n,bool);y[list(ix)]=True
                # There are 2^m T patterns. Use coordinate pairs to cut work.
                for value in range(max(1,2**(m-1) if m else 1)):
                    x=np.ones(n,bool)
                    x[list(ix)]=[(value>>j)&1 for j in range(m)]
                    def run(order):
                        return sw.audit(n,lambda i:y[i],[lambda i:x[i],lambda i:~x[i]],order,[1,1])
                    seed=Order()
                    ans=run(seed)
                    target=np.array([(y&~x).sum(),(y&x).sum()])
                    est=[ans.count]+[run(Order(i)).count for i in range(1,seed.num)]
                    for j,t in enumerate(target):
                        err=np.array(est)[:,j]-t
                        good[m,t].append((err.mean(),np.mean(err**2)))
        for (m,t),records in good.items():
            val=sm.exact(n,W,m)
            bias,mse=np.mean(records,0)
            self.assertAlmostEqual(bias,0.,places=11)
            self.assertAlmostEqual(mse,sm.evaluate(m,t,val['p'],val['q']),places=11)
        print('ordered switch checks',sum(len(v) for v in good.values()))


if __name__=='__main__':unittest.main()

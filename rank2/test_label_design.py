import unittest
import numpy as np
from scipy.optimize import minimize
from rank2.label_design import selection,rows,cap,dual,draw,radii,make
from rank2.label_cost import random_pairs,paired_score
from rank2.mt_eval import Calibrator,utility,normalize

class Designs(unittest.TestCase):
    def setUp(self):self.rng=np.random.default_rng(13)
    def test_support(self):
        for n,t,j in [(7,4,5),(8,10,2),(2,64,3)]:
            s=self.rng.integers(10,size=(n,t,j));w=normalize(self.rng.random(n))
            y=self.rng.random((n,t))
            P=selection(s,w)
            np.testing.assert_allclose(P@y.ravel(),np.einsum('n,nkj->kj',w,utility(s,y)[:,1:]),rtol=0,atol=1.e-12)
            if t<64:
                A=rows(P);active=np.max(abs(A),0)>0
                for b in [5,n*t-1,n*t]:
                    arms=make(P,b)
                    self.assertEqual(len(arms),8)
                    for name,(p,info) in arms.items():
                        self.assertAlmostEqual(p.sum(),b if name=='Absolute' else min(b,active.sum()))
                        self.assertTrue(np.all(p[active]>0))
                        if info:
                            _,V=radii(A,p)
                            self.assertAlmostEqual(V.max(),info['upper'])
                            self.assertLessEqual(info['lower'],info['upper']+1.e-12)
    def test_fix(self):
        for h in [[0,0,2,1,2,8,1],[3,7,1],[0,0,0],[3,3,3,3]]:
            p=cap(h,3)
            self.assertAlmostEqual(p.sum(),3.)
            self.assertTrue(np.all((p>=0)&(p<=1)))
        for _ in range(200):
            n=int(self.rng.integers(3,50))
            b=int(self.rng.integers(1,n))
            h=np.exp(3*self.rng.normal(size=n))
            lo=.5*cap(self.rng.random(n),b)
            p=cap(h,b,lo)
            L,R=0.,1./h.min()
            for iteration in range(72):
                z=(L+R)/2.
                if np.clip(z*h,lo,1).sum()>b:R=z
                else:L=z
            np.testing.assert_allclose(np.clip(z*h,lo,1.),p,atol=1.e-9)
    def test_dual(self):
        # Direct epigraph solver on small nonsymmetric matrices.
        for _ in range(14):
            A=self.rng.normal(size=(8,9));b=4
            floor=self.rng.random(9)*.22
            p,info=dual(A,b,floor)
            G=A*A/100
            res=minimize(lambda z:z[-1],np.r_[np.full(9,b/9),1.],
                 constraints=[dict(type='eq',fun=lambda z:z[:-1].sum()-b),
                 dict(type='ineq',fun=lambda z:z[-1]-G@((1-z[:-1])/z[:-1]))],
                 bounds=[(q,1.) for q in floor]+[(0.,None)],method='SLSQP',options=dict(ftol=1.e-10,maxiter=500))
            self.assertTrue(res.success)
            self.assertLessEqual(info['lower'],res.fun*100+1.e-7)
            self.assertLessEqual(res.fun*100,info['upper']+1.e-7)
            self.assertLess(info['gap'],.004)
    def test_pivotal(self):
        for i,p in enumerate([[0,1,.1,.9],[.125]*8,[.8,.9,.05,.25,1.,0],[1,1,0],[.2,.3,.4,.5,.6]]):
            y=draw(p,40000,i)
            self.assertTrue(np.all(y.sum(1)==round(sum(p))))
            self.assertTrue(np.max(abs(y.mean(0)-p))<.009)
            np.testing.assert_array_equal(draw(p,4,i),y[:4])
            cv=np.cov(y.T)
            self.assertLess(np.max(cv-np.diag(cv.diagonal())),.004)
    def test_simulate(self):
        from rank2.label_run import simulate,ARMS
        from rank2.incoming import percentile
        s=self.rng.integers(5,size=(42,6,4))
        y=self.rng.random(s.shape[:2]).ravel()
        w=normalize(self.rng.random(len(s)))
        u=selection(s,w)
        v=percentile(s).mean(2).ravel()
        z,bank=simulate(u,w,y,v,10,"toy","select",32)
        self.assertEqual(set(z),set(ARMS))
        for k,row in z.items():
            self.assertEqual(sum(row["center"]["counts"]),32)
            self.assertAlmostEqual(row["center"]["error"],bank[k].mean())
            self.assertLessEqual(row["max"],24)
            if k!="Bernoulli":
                self.assertEqual(row["bands"]["coverage"],1.)
                self.assertLessEqual(row["bands"]["maxBoth"],row["bands"]["maxCompletion"]+1.e-12)
    def test_pair_score(self):
        n,t,j=7,9,3
        u=self.rng.integers(5,size=(n,t,j))
        y=self.rng.integers(4,size=(n,t))
        w=normalize(self.rng.random(n))
        a,b=random_pairs(n,t,41,18,42)
        x=paired_score(u,y,w,a,b)
        for r in range(len(x)):
            ids=np.stack([a[r],b[r]],axis=1)
            v=normalize(w[a[r]//t])[None]
            for k in range(j):
                cal=Calibrator(u[:,:,k].ravel()[ids],y.ravel()[ids])
                self.assertAlmostEqual(cal.optimize(v)[0][0],x[r,k])

if __name__=='__main__':unittest.main()

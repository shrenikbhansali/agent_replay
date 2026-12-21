"""Validate the physical schedule against a conditional construction.
Checks use raw masks and a separate least-squares solve.
"""
import numpy as np
from math import isqrt
import unittest
from fractions import Fraction
import assisted_audit as a

n=50000

class Assisted(unittest.TestCase):
    def test_calls_and_reconstruction(self):
        rand=np.random.default_rng(90119)
        X=np.ones((n,7));X[:,1:]=rand.normal(size=(n,6))
        X[:,-1]=0;X[13,-1]=1
        for i,m in enumerate([0,1,2,20,70,192,273,654,1520,3058,6800,10500,16000,22700,24955,35100,42000,49998,49999,50000]):
            y=rand.permutation(n)<m
            if m and not y[13]:y[np.flatnonzero(y)[0]]=False;y[13]=True
            old=rand.random(size=(2,n))<.48
            rng=np.random.default_rng(271+i)
            costs=0
            cur=[];prev=[]
            stream=a.requests(X,rng)
            z=next(stream)
            while True:
                self.assertTrue(len(z.current)+len(z.previous)>0)
                before=set(cur)
                self.assertTrue(before.issuperset(z.previous))
                self.assertTrue(y[z.previous].all())
                cur.extend(z.current);prev.extend(z.previous)
                costs+=len(z.current)+2*len(z.previous)
                self.assertLessEqual(costs,n)
                try:z=stream.send((y[z.current],old[:,z.previous]))
                except StopIteration as end:
                    S=end.value;break
            self.assertEqual(len(set(cur)),len(cur))
            self.assertEqual(len(set(prev)),len(prev))
            self.assertEqual(S.cost,costs);self.assertEqual(S.cost,n)
            self.assertLessEqual(S.rounds,4)
            self.assertEqual(len(S.rows),len(set(S.rows)))
            self.assertEqual(set(S.rows),set(prev)|{j for j in cur if not y[j]})
            self.assertTrue(set(S.draws)<=set(cur[:384]))
            self.assertTrue(13 in S.rows)
            np.testing.assert_array_equal(y[S.rows],S.hit)
            np.testing.assert_allclose(S.total(X[S.rows]),X.sum(0),atol=1e-7)
            np.testing.assert_array_equal(S.previous[:,S.hit],old[:,S.rows[S.hit]])
            self.assertTrue(np.isfinite(S.weights).all())
            # Independent direct estimate in original feature coordinates.
            q=S.info
            turn=384+q['r']
            D=int(y[cur[:turn]].sum())
            self.assertEqual(D,q['D'])
            b=n-turn-2*D
            self.assertIn(b,(48848,48849,48850))
            self.assertEqual(b,q['b'])
            self.assertTrue(turn==384 or turn-1+2*int(y[cur[:turn-1]].sum())<=1149)
            y1=y[cur[turn:]]
            for p in [256,1024,4096,15360]:
                u=int(y1[:p].sum())
                if u>=64:break
            v=u+7+isqrt(4*u)
            grid=sorted(i*(1<<k)for k in range(15) for i in range(8,16))
            L=min(b-16128,3*(b-p)//4,next(g for g in grid if g*(p+2*v)>=2*b*v))
            self.assertEqual((L,u,p),(q['L'],q['H'],q['p']))
            c=int(y1[:b-L].sum())
            def h(c):
                r=Fraction(53*c,52*(b-L))
                return 2*min((L-1)//2,max(1+int(b*r/(1+2*r)),(c+2)*int(u>=9)))
            s=L-h(c);late=int(y1[b-L:b-h(c)].sum())
            self.assertEqual(2*q['J'],h(c))
            w=lambda z:Fraction(b-p,b-p-h(z))
            count=u+late*w(c)
            if c>u:count+=(c-u)*(w(c-1)+Fraction(late,s)*(w(c)-w(c-1)))
            self.assertEqual(count,Fraction(*q['q']))
            self.assertEqual(c,q['c'])
            sub=np.asarray(prev[D:])
            ob=cur[turn:]
            neg=np.asarray([j for j in ob if not y[j]],int)
            self.assertEqual(len(neg),q['nonhits'])
            self.assertEqual(len(sub),min(c+late,h(c)//2))
            weight=1/np.sqrt(np.linalg.qr(X,mode='reduced')[0][S.draws].__pow__(2).sum(1))
            for z in [y*(~old[0]),y*(~old[1]),y,rand.normal(size=n),X[:,4],X[:,6]]:
                co=np.linalg.lstsq(X[S.draws]*weight[:,None],z[S.draws]*weight,rcond=None)[0]
                resid=z-X@co
                val=(X@co).sum()+resid[cur[:turn]].sum()
                val+=(n-turn)/b*((float(count)*resid[sub].mean()if len(sub)else 0)
                           +(float(b-count)*resid[neg].mean()if len(neg)else 0))
                self.assertAlmostEqual(S.total(z[S.rows]),val,places=6)
            if not m:self.assertEqual(len(S.rows),n)
            print('case',m,turn,D,b,q['p'],S.rounds,S.eigen_min)

    def test_rank_and_extremes(self):
        rng=np.random.default_rng(90122)
        X=np.ones((n,1))
        for m in [0,n]:
            Y=np.full(n,m>0)
            z=a.audit(X,lambda j:Y[j],[lambda j:~Y[j]],rng)
            self.assertAlmostEqual(z.regressions[0],m,places=7)
            self.assertLessEqual(z.calibration_error,1.e-7)
        with self.assertRaises(ValueError):a.basis(np.ones((n,2)))
        with self.assertRaises(ValueError):a.basis(np.ones((n,8)))
        with self.assertRaises(ValueError):a.basis(np.zeros((n,1)))
        with self.assertRaises(ValueError):a.basis(np.ones((12,1)))

    def test_prescribed_adversary(self):
        # Deterministic table conditional on a fixed training sample.
        F=np.column_stack([np.ones(n),np.arange(n)%3])
        for K in [0,1,202,383,384]:
            driver=a.requests(F,np.random.default_rng(19222))
            req=next(driver)
            y=np.zeros(n,bool);y[req.current[:K]]=True
            while True:
                try:req=driver.send((y[req.current],np.zeros((2,len(req.previous)),bool)))
                except StopIteration as end:
                    z=end.value;break
            self.assertEqual(z.info['D'],K)
            self.assertEqual(z.cost,n)
            self.assertTrue(np.isfinite(z.regressions).all())
            self.assertTrue(np.allclose(z.total(F[z.rows]),F.sum(0)))

if __name__=='__main__':unittest.main(verbosity=2)

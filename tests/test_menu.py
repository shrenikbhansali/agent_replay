from unittest import TestCase,skipUnless
import numpy as np
import math,itertools,importlib.util
from menu import *


class TestMenu(TestCase):
    def test_square_grid_witness(self):
        for a in range(1,6):
            for b in range(1,6):
                t,h,d,Y=grid(a,b)
                self.assertAlmostEqual((Y*t.f).sum(),d)
                self.assertTrue(np.max(abs(t.A@Y))<1e-8)
                self.assertAlmostEqual(np.linalg.norm(Y,axis=1).sum(),float(a*b>max(a,b)))
                self.assertAlmostEqual(np.linalg.norm(t.f-t.A.T@h,axis=1).max(),d)
                self.assertEqual(t.nullity,(a-1)*(b-1))

    def test_allocation(self):
        rng=np.random.default_rng(937)
        for m in (1,2,6,20):
            for k in (1,2,4,7):
                for _ in range(4):
                    v=rng.random((m,k))**2
                    v[rng.random(v.shape)<.43]=0
                    w=rng.dirichlet(np.ones(m))
                    result=allocation(v,w)
                    self.assertLessEqual(result['upper']-result['lower'],1e-5)
                    self.assertAlmostEqual(result['p'].sum(),1.)

    def test_design_single_batch(self):
        rng=np.random.default_rng(734)
        t,_,_,_=grid(2,2)
        u=Kind(np.array([[.9,.3,.4],[.1,.7,.6]]),rng.normal(size=(3,4)))
        types=[t,u]
        z=[rng.uniform(.01,2,size=len(v.A)) for v in types]
        h=[rng.normal(size=(len(v.A),4)) for v in types]
        for states in ([1,2,2],[0,1,1],[3,0,0]):
            columns=np.stack([t.f[states[0]],t.f[states[1]],u.f[states[2]]])
            A=[t.A[:,states[0]],t.A[:,states[1]],u.A[:,states[2]]]
            result=np.zeros(4);mass=0.
            for outcome in itertools.product(*[np.flatnonzero(a) for a in A]):
                prob=np.prod([a[j] for a,j in zip(A,outcome)])
                logs=[np.array(outcome[:2]),np.array(outcome[2:])]
                pi=np.r_[z[0][logs[0]],z[1][logs[1]]]
                pi/=pi.sum()
                for pick in itertools.product(range(3),repeat=2):
                    sampled=estimate(types,logs,z,h,np.array(pick),{i:states[i] for i in pick})
                    weight=prob*np.prod(pi[list(pick)])
                    mass+=weight;result+=weight*sampled
            self.assertAlmostEqual(mass,1.)
            self.assertTrue(np.allclose(result,columns.mean(0)))

    def test_fisher_and_divergence_identity(self):
        # Three outcomes per side, one common audit, two independently generated states.
        # Choose the index by the observed logs, so the missing derivative matters.
        t,_,d,Y=grid(3,3)
        u,_,_=np.linalg.svd(Y.T,full_matrices=False)
        U=u[:,:4]
        p=np.linalg.norm(Y,axis=1)
        v=Y@U/p[:,None]
        self.assertTrue(np.allclose(np.linalg.norm(v,axis=1),1))
        m=t.A@p
        theta=np.array([.16,-.07,.23,.11])
        pt=p*(1+v@theta)
        self.assertTrue(np.allclose(t.A@pt,m))
        score2=0.;grad=np.zeros((4,4));gp=np.zeros_like(grad)
        for a,b in itertools.product(range(6),repeat=2):
            k,l=(a,b) if a<b else (b,a)
            q=pt*t.A[k]/m[k]
            post=p*t.A[l]/m[l]
            deriv=U.T@t.f.T@(post[:,None]*v)
            gp+=m[a]*m[b]*deriv/2
            for j in np.flatnonzero(q):
                likelihood_score=v[j]/(1+v[j]@theta)
                mass=m[a]*m[b]*q[j]
                score2+=mass*(likelihood_score@likelihood_score)
                y=U.T@t.f[j]
                grad+=mass*np.outer(y,likelihood_score)/2
        self.assertLessEqual(score2,1/(1-theta@theta))
        self.assertAlmostEqual(np.trace(grad+gp),d)
        self.assertAlmostEqual(np.trace(gp),d/2)

    def test_dual_example(self):
        b=np.sqrt(2)-1
        a=np.array([[1.,b],[b,1.]])
        w=np.ones(2)/2
        C,lam=shift_constant(a,w)
        design=allocation(a**2,w)
        self.assertAlmostEqual(C,1/np.sqrt(2))
        self.assertAlmostEqual(design['upper'],np.sqrt(2-np.sqrt(2)))
        self.assertGreater(design['lower'],C+.05)
        rng=np.random.default_rng(322)
        for m,k in [(3,2),(2,5),(6,3)]:
            a=rng.random((m,k))
            w=rng.dirichlet(np.ones(m))
            C,_=shift_constant(a,w)
            D=allocation(a*a,w)['upper']
            self.assertLessEqual(C,D+1e-7)
            self.assertLessEqual(D/C,(math.sqrt(math.log(k)+1/math.e)+2)/math.sqrt(math.pi))


@skipUnless(importlib.util.find_spec('cvxpy'),'requires env/cone_setup.sh with jobs/cone.sh')
class TestConic(TestCase):
    def test_radius(self):
        for a,b in ((2,2),(3,3),(3,4)):
            t,h,d,y=grid(a,b)
            opt=vector_radius(t)
            self.assertAlmostEqual(d,opt['value'],places=6)
        ring=np.ones((3,3),int)-np.eye(3,dtype=int)
        t=Kind(pair_channel(ring),np.eye(6))
        self.assertAlmostEqual(vector_radius(t)['value'],1/np.sqrt(6),places=6)

    def test_cone_shift(self):
        b=np.sqrt(2)-1
        a=np.array([[1.,b],[b,1.]])
        w=np.ones(2)/2;types=[shifts(row) for row in a]
        m=[t.A@np.full(len(t.f),1/len(t.f)) for t in types]
        opt=batch_at(types,w,m)
        result=verify_batch(types,w,m,opt)
        self.assertAlmostEqual(math.sqrt(opt['value']),math.sqrt(2-math.sqrt(2)),places=5)
        self.assertAlmostEqual(max(result),opt['value'],places=5)
        for t,z in zip(types,a):
            for x in (.0,.2,.5,.72,1.):
                lam=np.array([x,1-x])
                radius=vector_radius(t,lam)['value']
                self.assertAlmostEqual(radius,np.max(z*np.sqrt(lam)),places=6)

    def test_fixed_m(self):
        # Two states per side, for any nontrivial first law. Independently verify primal budget.
        t,_,_,_=grid(2,2)
        mass=[t.A@np.array([.58,.17,.16,.09])]
        w=np.array([1.])
        opt=batch_at([t],w,mass,floor=.002,max_rate=10)
        v=verify_batch([t],w,mass,opt)
        self.assertAlmostEqual(v.max(),opt['value'],places=6)
        self.assertLessEqual(opt['value'],.25**2+.0001)

    def test_rank_collapse(self):
        rng=np.random.default_rng(79)
        masks=[np.ones((2,2),bool),~np.eye(3,dtype=bool)]
        for M in masks:
            t=Kind(pair_channel(M),rng.standard_normal((M.sum(),4)))
            h,d=scalar_opt(t)
            self.assertEqual(t.nullity,1)
            for _ in range(3):
                lam=rng.dirichlet(np.ones(4))
                value=vector_radius(t,lam)
                self.assertAlmostEqual(value['value']**2,lam@(d*d),places=6)

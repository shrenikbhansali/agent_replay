import itertools
from unittest import TestCase
import numpy as np
from capped import *
from audit import Audit


class TestCapped(TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(4563)
        self.p=self.rng.dirichlet(np.ones(4),size=4)
        self.f=np.array([[0.,1.,0.,0.],[.1,.2,.3,.4],[-1.,1.,1.,0.],[1.,1.,1.,1.]])
        self.a=Audit(self.p,self.f)

    def test_joint(self):
        from scipy.optimize import minimize
        a=self.a
        s,curve=joint_alloc(a,.25,max_iter=120,tol=1e-5)
        self.assertTrue((np.diff(curve[:,0])<=1e-7).all())
        self.assertLessEqual(curve[-1,2],.25+1e-8)
        self.assertLess(curve[-1,1],.01*curve[0,0])
        # Independent dense constrained solver, slightly positive boundary.
        def objective(x):
            rule=solve_positive(a,x.reshape(a.mass.shape))
            return (a.mu*a.optimal_variance(rule)).sum()/a.n
        def cost(x):return .25-a.expected_cost(x.reshape(a.mass.shape))
        ref=minimize(objective,np.full(a.mass.size,.25),method='SLSQP',bounds=[(1e-6,1.)]*a.mass.size,
                     constraints={'type':'ineq','fun':cost},options={'ftol':1e-10,'maxiter':150})
        self.assertTrue(ref.success,ref.message)
        self.assertLessEqual(abs(curve[-1,0]-ref.fun),curve[-1,1]+1e-6)

    def test_allocation(self):
        rng=self.rng
        for i in range(40):
            n=rng.integers(1,7,4)
            s=rng.random(4)
            b=rng.integers(len(n),n.sum()+1)
            ours=allocate_counts(n,s,b)
            obj=lambda x:np.sum(s*n/x)
            vals=[obj(np.asarray(t)) for t in itertools.product(*[range(1,int(v)+1) for v in n]) if sum(t)==b]
            self.assertAlmostEqual(min(vals),obj(ours))

    def test_expected_error(self):
        a=self.a
        alloc,path=joint_alloc(a,.3)
        y=np.array([[1,1],[0,1],[0,0],[1,0]])
        e=2*y[:,0]+y[:,1];ix=np.arange(4)
        truth=np.mean(a.f[ix,e])
        for s in [Surrogate.conditional(a),Surrogate.conditional(a,True),
                  Surrogate.inverse(a,alloc),Surrogate.projected(a,self.rng.normal(size=(4,4)))]:
            for budget in (1,2,3,4):
                for order in ('mean','variance','uniform','width'):
                    mean=0.;vtotal=0.;second=0.;first=[]
                    for t in itertools.product((0,1),repeat=4):
                        v=np.array(t);log=y[ix,v]+2*v
                        plan=s.design(log,budget,order)
                        sel=plan.select(self.rng)
                        assert len(np.unique(sel))==min(len(plan.idx),budget)
                        residual=s.G[ix,e,log]-s.center[ix,log]
                        bias,var=plan.conditional_error(residual,4)
                        samples=[]
                        sets=[list(itertools.combinations(g,k)) for g,k in
                               zip(np.split(plan.idx,np.cumsum(plan.sizes)[:-1]),plan.draws)]
                        for tup in itertools.product(*sets):
                            ids=np.asarray(sum(tup,()),dtype=int)
                            score=s.estimate(log,plan,ids,y[ids,1-v[ids]])
                            samples.append(score)
                        first.append(np.mean(s.G[ix,e,log]))
                        self.assertAlmostEqual(np.mean(samples),first[-1],places=7)
                        self.assertAlmostEqual(np.var(samples),var,places=7)
                        mean+=np.mean(samples)/16
                        vtotal+=np.mean((np.array(samples)-truth)**2)/16
                        second+=var/16
                    self.assertAlmostEqual(mean,truth,places=7)
                    self.assertAlmostEqual(vtotal,np.var(first)+second,places=7)

    def test_conditional_minimax(self):
        f=np.tile([0,1,1,0],(4,1)).astype(float)
        a=Audit(self.p,f)
        s=Surrogate.conditional(a,True)
        log=np.zeros(4,dtype=int)
        for b in range(5):
            plan=s.design(log,b,'uniform',shrink=True)
            vals=[]
            for labels in itertools.product((0,1),repeat=4):
                z=np.asarray(labels)
                bias,var=plan.conditional_error(z-.5,4)
                vals.append(bias*bias+var)
                ids=plan.select(self.rng)
                self.assertTrue(0<=s.estimate(log,plan,ids,z[ids])<=1.)
            self.assertAlmostEqual(math.sqrt(max(vals)),.5*population_rate(4,b))

    def test_unbiased_uniform_without_replacement(self):
        import price_runs as pr
        for n in range(2,7):
            r=self.rng.normal(size=(n,2))
            for b in range(1,n+1):
                empirical=[]
                for d in itertools.product((0,1),repeat=n):
                    s=r[np.arange(n),d]
                    empirical.extend([np.mean(s[list(u)])-np.mean(s) for u in itertools.combinations(range(n),b)])
                vv=pr.targeted_variance(r.mean(1),(r**2).mean(1),b)
                self.assertAlmostEqual(vv,np.var(empirical),places=8)

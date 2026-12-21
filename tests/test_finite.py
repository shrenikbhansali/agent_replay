import itertools
import math
import numpy as np
from unittest import TestCase
from scipy.stats import betabinom
from finite import *
from minimax import pair_projection,channel_projection


class TestFinite(TestCase):
    def test_exact_population_risk(self):
        f=np.array([[0.,1.],[1.,0.]])
        p=pair_projection(np.ones_like(f,bool),f,True)
        self.assertAlmostEqual(p.delta,.5)
        for m in range(1,31):
            plan=FinitePlan([p]*m)
            for b in range(m+1):
                rate=population_rate(m,b)
                cert=plan.certificate(b)
                self.assertAlmostEqual(cert['upper'],.5*rate)
                self.assertAlmostEqual(cert['lower'],cert['upper'])
                risks=[]
                for t in range(m+1):
                    vals=np.r_[np.zeros(t),np.ones(m-t)].astype(int)
                    obs=plan.offline((np.zeros(m),vals-.5),b)
                    risks.append(obs['rmse'])
                    if b:
                        self.assertAlmostEqual(obs['rmse'],cert['upper'])
                    else:
                        self.assertAlmostEqual(obs['rmse'],abs(.5-t/m))
                self.assertAlmostEqual(max(risks),cert['upper'])
                if 0<b<m-1:
                    a=prior_concentration(m,b)
                    self.assertAlmostEqual((m+a)*b/(m*(b+a)),1-rate)
                    k=np.arange(b+1)
                    pk=betabinom.pmf(k,b,a/2,a/2)
                    z=a/2+k;w=a/2+b-k
                    postvar=4*z*w/((a+b)**2*(a+b+1))
                    en=4*z*w/((a+b)*(a+b+1))
                    self.assertAlmostEqual((1-b/m)**2*(pk@(postvar+en/(m-b))),rate**2)

    def test_trim(self):
        p=pair_projection(np.ones((2,2),bool),np.array([[0,1],[0,0]]),True)
        plan=FinitePlan([p]*12)
        for b in range(1,12):
            low=plan.lower(b)
            self.assertAlmostEqual(low,max(0.,.25-b/24)*population_rate(12,b)/(1-b/12))
        m=np.array([.25,1.,.5,.25])
        v=np.array([-3.,-4.,2.,3.])
        self.assertAlmostEqual(upper_tail(m,v,1),1.)

    def test_estimate(self):
        rng=np.random.default_rng(40)
        masks=[np.array([[1,1],[1,0]],bool),np.ones((2,2),bool)]
        for equal in [True,False]:
            plans=[pair_projection(masks[int(i>0)],np.array([[0.,1.],[0.,0.]])*(1 if equal else i+1),True) for i in range(4)]
            plan=FinitePlan(plans)
            truth=[0,1,1,2]
            tau=np.mean([p.f[k] for p,k in zip(plans,truth)])
            for b in range(5):
                cert=plan.certificate(b)
                checks=plan.offline(plan.moments(truth),b)
                self.assertLessEqual(checks['rmse'],cert['upper']+1e-9)
                self.assertLessEqual(cert['lower'],cert['upper']+1e-9)
                self.assertGreaterEqual(plan.bound_alpha(b),checks['rmse']-1e-7)
                for _ in range(5):
                    req=plan.sample(b,rng)
                    self.assertLessEqual(len(req.unique),b)
                prob=0.;avg=0.;err=0.
                if b>=plan.m or b==0:requests=[(req,1.)]
                elif equal:
                    seq=list(itertools.combinations(plan.active,b))
                    requests=[(Request(np.array(z),np.array(z),req.gamma),1/len(seq)) for z in seq]
                else:
                    seq=list(itertools.product(plan.active,repeat=b))
                    requests=[(Request(np.array(z),np.unique(z),req.gamma),np.prod(plan.prob[list(z)])) for z in seq]
                for req,p in requests:
                    for lg in itertools.product(*[np.flatnonzero(k.channel[:,t]) for k,t in zip(plans,truth)]):
                        w=p/2**4
                        score=plan.estimate(lg,req,{i:truth[i] for i in req.unique})
                        prob+=w;avg+=w*(score-tau);err+=w*(score-tau)**2
                self.assertAlmostEqual(prob,1.)
                self.assertAlmostEqual(avg,checks['bias'])
                self.assertAlmostEqual(math.sqrt(err),checks['rmse'])

    def test_rectangular_channel(self):
        rng=np.random.default_rng(43)
        for step in range(9):
            A=rng.dirichlet(np.ones(3),size=6).T
            p=channel_projection(A,rng.normal(size=6))
            plan=FinitePlan([p]*9)
            for b in range(10):
                cert=plan.certificate(b)
                self.assertGreaterEqual(cert['lower'],cert['weak']-1e-7)
                self.assertLessEqual(cert['lower'],cert['upper']+1e-7)

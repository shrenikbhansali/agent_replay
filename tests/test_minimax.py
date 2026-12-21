from collections import deque
from itertools import product
import math
from unittest import TestCase
import numpy as np
from scipy.special import betaln
from minimax import *


def cycle_length(mask,k):
    remaining=mask.copy()
    i,j=divmod(k,3)
    remaining[i,j]=False
    adj=[[] for _ in range(6)]
    for x,y in zip(*np.where(remaining)):
        adj[x].append(3+y);adj[3+y].append(x)
    q=deque([(i,0)])
    seen={i}
    while q:
        node,d=q.popleft()
        if node==3+j:return d+1
        for other in adj[node]:
            if other not in seen:
                seen.add(other);q.append((other,d+1))
    return np.inf


class TestMinimax(TestCase):
    def test_bipartite_exhaustive(self):
        count=0
        for code in range(1,512):
            mask=((code>>np.arange(9))&1).astype(bool).reshape(3,3)
            for j in np.flatnonzero(mask):
                f=np.eye(9)[j].reshape(3,3)
                p=pair_projection(mask,f)
                self.assertTrue(p.validate())
                self.assertAlmostEqual(p.delta,1/cycle_length(mask,j))
                count+=1
        self.assertEqual(count,2304)

    def test_lp(self):
        rng=np.random.default_rng(95)
        for _ in range(100):
            mask=rng.integers(2,size=(3,3)).astype(bool);mask[0,0]=True
            f=rng.normal(size=(3,3))
            p=pair_projection(mask,f)
            v=pair_projection(mask,f,refine=True)
            q=channel_projection(p.channel,p.f)
            self.assertAlmostEqual(p.delta,q.delta)
            self.assertAlmostEqual(p.delta,v.delta)
            self.assertLessEqual(v.kappa2,p.kappa2+1e-7)
            if p.delta>1e-9:
                up=2*np.maximum(q.witness,0)
                dn=2*np.maximum(-q.witness,0)
                np.testing.assert_allclose(p.channel@up,p.channel@dn,atol=1e-8)
                self.assertAlmostEqual((up-dn)@p.f,2*p.delta)

    def test_general_finite_channel(self):
        rng=np.random.default_rng(89)
        for m,n in [(1,3),(2,4),(5,12),(7,4)]:
            for _ in range(5):
                A=rng.random((m,n));A/=A.sum(0)
                p=channel_projection(A,rng.normal(size=n))
                self.assertTrue(p.validate())
                if m>=n:self.assertLess(p.delta,1e-8)
                y=rng.normal(size=m)
                self.assertLess(channel_projection(A,A.T@y).delta,1e-8)

    def test_bernoulli_bayes_risk(self):
        for B in (1,2,3,4,13,19,100):
            a=np.sqrt(B)/2
            ans=0.
            for wins in range(B+1):
                r,s=a+wins,a+B-wins
                prob=math.comb(B,wins)*np.exp(betaln(r,s)-betaln(a,a))
                ans+=prob*4*r*s/((r+s)**2*(r+s+1))
            self.assertAlmostEqual(ans,1/(1+np.sqrt(B))**2,places=10)

    def test_exact_risk_adaptive_lower_and_upper(self):
        p1=pair_projection(np.ones((2,2)),np.eye(2),True)
        p2=pair_projection(np.ones((2,2)),np.array([[1.,0],[0,0]]),True)
        p3=pair_projection(np.array([[True,False],[True,True]]),np.eye(2),True)
        plan=AuditPlan([p1,p2,p3])
        rng=np.random.default_rng(199)
        for truth in product(range(4),range(4),range(3)):
            y=np.mean([p.f[k] for p,k in zip(plan.plans,truth)])
            for B in (0,1,2):
                mass=loss=0.
                for sides in product([0,1],repeat=3):
                    log=[np.flatnonzero(p.channel[:,k])[d] for d,k,p in zip(sides,truth,plan.plans)]
                    for samples in product(range(2),repeat=B):
                        idx=np.array(samples,dtype=int)
                        prob=np.prod(plan.prob[idx])/8
                        req=Request(idx,np.unique(idx),np.sqrt(B)/(1+np.sqrt(B)))
                        z=plan.estimate(log,req,{i:truth[i] for i in req.unique})
                        loss+=prob*(z-y)**2
                        mass+=prob
                self.assertAlmostEqual(mass,1.)
                self.assertAlmostEqual(np.sqrt(loss),plan.actual(truth,B)['rmse'],places=9)
                self.assertLessEqual(np.sqrt(loss),plan.bounds(B)['upper']+1e-8)
                self.assertLessEqual(len(plan.request(B,rng).unique),B)

    def test_transcript_simulation(self):
        # Two cases. The logged endpoint and its value in case 0 determine which pair is requested.
        def world(p,t):return 2*(t*np.maximum(p.witness,0)+(1-t)*np.maximum(-p.witness,0))
        A=[pair_projection(np.ones((2,2)),np.eye(2)),
           pair_projection(np.ones((2,2)),np.array([[1.,1.],[1.,0.]]))]
        for t in (0,.1,.25,.5,.83,1.):
            truth=np.zeros((4,4,4));sim=truth.copy()
            for u,v in product(range(4),repeat=2):
                k=int((u==0)^(v==3))
                for x,y in product(range(4),repeat=2):
                    a,b=A[0],A[1]
                    truth[u,v,(x,y)[k]]+=a.channel[u,x]*b.channel[v,y]*world(a,t)[x]*world(b,t)[y]
                for w,prior in [(1,t),(0,1-t)]:
                    # Logs marginalized over the independent signs never change with t.
                    pu=A[0].channel[u]@world(A[0],.5);pv=A[1].channel[v]@world(A[1],.5)
                    posterior=A[k].channel[(u,v)[k]]*world(A[k],w)
                    sim[u,v,:]+=pu*pv*prior*posterior/posterior.sum()
            np.testing.assert_allclose(sim,truth,atol=1e-10)
            self.assertAlmostEqual(sim.sum(),1.)

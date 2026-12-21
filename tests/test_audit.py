from itertools import product
from unittest import TestCase
import numpy as np
from audit import Audit,incidence
from minimax import pair_projection


class TestAudit(TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(81)
        n=72
        pi=self.rng.random((n,9))
        pi[self.rng.random(pi.shape)<.5]=0.
        pi[:,0]+=.005
        self.p=pi/pi.sum(1,keepdims=True)
        self.f=self.rng.normal(size=pi.shape)
        self.A=Audit(self.p,self.f)

    def test_rate(self):
        a=self.A
        for key in ['fixed','relevant','record','ambiguous','conditional']:
            for budget in [.0001,.02,.3,.9]:
                rates=a.rates(budget,key)
                self.assertLessEqual(a.expected_cost(rates),budget+1e-9)
                score=a.optimal(rates)
                self.assertLess(a.check(score),1e-7)
                # Reference minimum variance dominates endpoint-conditioned AIPW for every row.
                variance=a.optimal_variance(score)
                aipw=a.aipw_variance(rates)
                self.assertTrue(((a.mu*(variance-aipw)).sum(1)<1e-7).all())

    def test_direct_enumeration(self):
        a=self.A
        f=a.f
        q=a.rates(.025,'conditional')
        sol=a.optimal(q)
        v=a.optimal_variance(sol)
        ref=a.aipw_variance(q)
        for i,e in zip(*np.nonzero(self.p)):
            mu=var=drvar=0
            for j in [e//3,3+e%3]:
                for audited in (True,False):
                    weight=(q[i,j] if audited else (1-q[i,j]))/2
                    if weight==0:continue
                    est=sol.both[i,e] if audited else sol.one[i,j]
                    mu+=weight*est
                    var+=weight*(est-f[i,e])**2
                    dr=a.mean[i,j]
                    if audited:dr+=(f[i,e]-dr)/q[i,j]
                    drvar+=weight*(dr-f[i,e])**2
            self.assertAlmostEqual(mu,f[i,e],places=7)
            self.assertAlmostEqual(v[i,e],var,places=7)
            self.assertAlmostEqual(ref[i,e],drvar,places=7)

    def test_weighted_kkt(self):
        # Independent weighted least-squares solution on observed symbols.
        a=self.A
        rates=self.rng.uniform(.03,.98,size=a.mass.shape)
        sol=a.optimal(rates)
        for i,keep in enumerate(a.used):
            W=a.W[keep]
            G=np.hstack((.5*W*(1-rates[i])[None,:],np.diag(.5*(W@rates[i]))))
            prob=a.mu[i,keep]@G
            sel=prob>0
            ans=np.linalg.lstsq(G[:,sel]/np.sqrt(prob[sel]),a.f[i,keep],rcond=None)[0]/np.sqrt(prob[sel])
            np.testing.assert_allclose(ans,np.r_[sol.one[i],sol.both[i,keep]][sel],atol=1e-8)

    def test_misspecification_and_sampling(self):
        # The reference is nonuniform. Simulate 10,000 repeats of one fixed heterogeneous corpus.
        a=self.A; n=a.n
        true=np.array([self.rng.choice(np.flatnonzero(p)) for p in self.p])
        q=a.rates(.18,'conditional')
        sol=a.optimal(q)
        y=a.f[np.arange(n),true].mean()
        risk=a.optimal_variance(sol)[np.arange(n),true].mean()/n
        obs=np.where(self.rng.random((10000,n))<.5,true[None,:]//3,3+true[None,:]%3)
        reveal=self.rng.random(obs.shape)<q[np.arange(n),obs]
        vals=sol.one[np.arange(n),obs]
        values=np.where(reveal,sol.both[np.arange(n),true],vals)
        rows=values.mean(1)
        self.assertLess(abs(rows.mean()-y),6*np.sqrt(risk/len(rows)))
        self.assertLess(abs(rows.var()/risk-1),.10)
        for trial in range(15):
            ix=reveal[trial]
            other=np.where(obs[trial]<3,true%3,true//3)[ix]
            np.testing.assert_allclose(a.sampled(sol,obs[trial],ix,other),values[trial])

    def test_all_supports(self):
        # Direct identifiability of each cell on every support shape agrees with graph cycles.
        W=incidence(3)
        signatures=(np.arange(1,512)[:,None]>>np.arange(9)[None,:])%2
        mu=signatures/signatures.sum(1,keepdims=True)
        for j in range(9):
            f=np.broadcast_to(np.eye(9)[j],mu.shape)
            a=Audit(mu,f)
            can=a.cycle_energy()<1e-14
            expected=np.array([pair_projection(w.reshape(3,3),f[0].reshape(3,3)).delta==0 for w in signatures])
            np.testing.assert_array_equal(can,expected)
            identified=Audit(mu[can],f[can])
            self.assertLess(identified.check(identified.optimal(identified.rates(0.))),1e-7)
            if (~can).any():
                with self.assertRaises(ValueError):a.optimal(a.rates(0.))

    def test_spectral_limit_and_design(self):
        a=self.A
        np.testing.assert_allclose(a.variance_curve(1e-8)*1e-8,a.cycle_energy(),atol=1e-6)
        p=a.fixed_alloc(.05)
        self.assertLess(abs(p.mean()-.05),1e-5)
        self.assertLessEqual(a.variance_curve(p).mean(),a.variance_curve(.05).mean()+1e-6)
        opt=a.optimal(a.rates(p))
        np.testing.assert_allclose(a.variance_curve(p),np.sum(a.mu*a.optimal_variance(opt),axis=1),atol=1e-6)

    def test_support_failure(self):
        a=self.A
        q=a.rates(.3)
        sol=a.optimal(q)
        with self.assertRaises(AssertionError):a.sampled(sol,np.zeros(a.n,int),np.ones(a.n,bool),np.full(a.n,3))
        with self.assertRaises(AssertionError):Audit(np.zeros_like(self.p),self.f)

"""Finite protocols, integer witnesses, callback invariants, and tiny exact games."""
import itertools
import math
import unittest
from fractions import Fraction
import numpy as np

from test_batches import Order,hyper
import panel_fifty as pf
import fifty_risk as fr
import round_guarantees as rg
import switch_moments as sm
import dense


def independent_guard_risk(n,m,t,W):
    """Average the two count moments over all prefix and suffix hit counts."""
    if n<16*W:
        s,j=rg.switch_finite.fixed(n,W)
        return float(dense.screen(n,t,m,s,j))*n**2
    p=n//2
    loss=0.
    for H,prob in hyper(n,m,p):
        J=min(n//(6*W),max(math.isqrt(n//W)//2,4*(H+1)))
        L=3*W*J
        for u,g in hyper(n-p,m-H,n-p-L):
            c=H+u
            h=W*min(J,c+1)
            for a,q in hyper(L,m-c,L-h):
                j=min(c+a,h//W)
                P,Q=sm.kernel(m,L,h,c,a,j)
                loss+=prob*g*q*sm.evaluate(m,t,P,Q)
    return loss


class Fifty(unittest.TestCase):
    def test_rational_lower(self):
        a=rg.two_bound(50000,2,6,Fraction(1,28),Fraction(1,171))
        self.assertEqual(a,Fraction(1226599313,36805496))
        b=rg.sequential_bound(50000,2,29,Fraction(1,58))
        self.assertGreater(b,Fraction(85,100))
        self.assertGreater(a,Fraction(143,100)*23)
        with self.assertRaises(ValueError):rg.two_bound(50,2,50,Fraction(1,1000),.5)

    def test_integer_bands(self):
        upper={0:256,2:512,6:1024,17:2048,43:4096,110:8192,250:16384,6250:43750}
        for v in range(6251):
            L=next(z for hi,z in upper.items() if v<=hi)
            self.assertEqual(L,pf.length(v))
        for i,L in upper.items():
            for c in range(0 if i<6250 else 251,50000-L+1):
                if i==6250:
                    b=min(6250,2*c)
                    j=math.ceil(Fraction(25000*b,6250+b))
                else:
                    j=min(L//4,c+1+c*L//(50000-L)+math.isqrt(25000*L*L*c)//400000)
                h=pf.reserve(L,c)
                self.assertEqual(2*j,h)
                self.assertTrue(2<=h<L and L<=3*(L-h))

    def test_callbacks(self):
        n=pf.N
        rng=np.random.default_rng(880918)
        for k in [1,2]:
            for m in [0,1,3,10,30,90,200,500,1000,1900,2000,2300,3000,25000,49999,50000]:
                hits=np.arange(n)<m
                old=[rng.random(n)<p for p in (.7,.13)][:k]
                trace=[]
                def fn(slot,values):
                    def query(idx):
                        trace.append((slot,idx.copy()))
                        self.assertEqual(len(idx),len(np.unique(idx)))
                        return values[idx]
                    return query
                r=pf.audit(fn(-1,hits),[fn(i,x) for i,x in enumerate(old)],rng)
                self.assertLessEqual(r.cost,n)
                self.assertLessEqual(r.rounds,4)
                cur=np.concatenate([a for p,a in trace if p<0])
                self.assertEqual(r.current,len(set(cur)))
                self.assertEqual(r.C,hits[cur].sum())
                self.assertEqual(r.rounds,sum(p<0 for p,_ in trace)+int(r.verified>0))
                self.assertEqual(r.cost,len(cur)+2*r.verified)
                if not r.verified:
                    self.assertEqual(r.C,0)
                    np.testing.assert_array_equal(r.count,np.zeros(k))
                    continue
                last=trace[-1][1]
                self.assertTrue(hits[last].all())
                self.assertTrue(np.isin(last,cur).all())
                w=np.where(np.isin(last,cur[:n-r.L]),1.,r.L/(r.L-r.h))
                for i,(slot,arr) in enumerate(trace[-k:]):
                    self.assertEqual(slot,i)
                    np.testing.assert_array_equal(last,arr)
                    self.assertAlmostEqual(r.count[i],w@(~old[i][last])*(r.C/r.verified),places=8)
        with self.assertRaises(ValueError):
            pf.audit(lambda i:np.zeros(len(i))+3,[lambda i:np.zeros(len(i))],rng)
        with self.assertRaises(ValueError):
            pf.audit(lambda i:np.zeros(len(i)),[],rng)
        with self.assertRaises(ValueError):
            pf.audit(lambda i:np.ones(len(i)),[lambda i:np.zeros((len(i),1))],rng)

    def test_singleton_probability(self):
        # A singleton late in the order faces L=256 and h=2. The
        # weighted Bernoulli has unconditional MSE h*L/(n*(L-h)).
        self.assertAlmostEqual(fr.risks(1,[1])[0]*pf.N**2,2*256/(50000*254),places=13)
        self.assertEqual(fr.risks(0,[0])[0],0.)
        self.assertEqual(fr.risks(50000,[50000])[0]>=0.,True)
        d=fr.conditional(1779)
        q=d['v']*25000/1779**2
        self.assertTrue(1.42954<q<1.42955)

    def test_guard_all_orders(self):
        """Each singleton/color location and admissible verification subset."""
        for n,W,maximum in [(6,2,6),(7,1,7),(16,1,4)]:
            for m in range(maximum+1):
                loss=np.zeros(m+1)
                bias=np.zeros(m+1)
                count=np.zeros(m+1,int)
                for pos in itertools.combinations(range(n),m):
                    y=np.zeros(n,bool);y[list(pos)]=True
                    x=y.copy()
                    def run(rng):return rg.audit(n,lambda i:y[i],[lambda i:x[i]],rng,[W])
                    r0=Order()
                    ans=run(r0)
                    self.assertTrue(ans.cost<=n and ans.rounds<=4)
                    self.assertEqual(ans.count[0],0)
                    for t in range(m+1):
                        for success in itertools.combinations(pos,t):
                            x[list(success)]=False
                            for rank in range(r0.num):
                                z=run(Order(rank))
                                self.assertTrue(z.cost<=n and z.rounds<=4)
                                er=z.count[0]-t
                                bias[t]+=er/r0.num
                                loss[t]+=er**2/r0.num
                            count[t]+=1
                            x[list(success)]=True
                for t in range(m+1):
                    self.assertEqual(count[t],math.comb(n,m)*math.comb(m,t))
                    self.assertAlmostEqual(bias[t]/count[t],0,places=11)
                    risk=independent_guard_risk(n,m,t,W)
                    self.assertAlmostEqual(risk,loss[t]/count[t],places=10)
                    self.assertLessEqual(risk*n/(W*max(1,m)**2),16.0)


if __name__=='__main__':unittest.main()

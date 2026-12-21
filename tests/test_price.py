"""Validate the weighted hindsight screen, including cents with zero risk."""
import numpy as np
import unittest
import dense,panel_risk


class Price(unittest.TestCase):
    def test_allocations(self):
        rng=np.random.default_rng(767)
        for k in (1,2,3,10,20,61):
            for _ in range(60):
                n=int(rng.integers(2,100))+k
                M=int(rng.integers(1+k,(1+k)*n+1))
                m=int(rng.integers(n+1))
                ts=rng.integers(0,m+1,2)
                y,j,val=dense.best_screen(n,m,ts,M,price=k)
                self.assertEqual(len(val),2)
                self.assertLessEqual(y+j*k,M)
                x=np.arange(1,(M-1)//k+1)
                a=np.minimum(n,M-k*x)
                v=np.stack([dense.screen(n,t,m,a,x) for t in ts])
                self.assertAlmostEqual(v.max(0).min(),val.max(),places=12)

    def test_ledgers(self):
        rng=np.random.default_rng(76)
        for n in [300,1319,12032]:
            for counts in [rng.multinomial(n,np.ones(8)/8),np.array([n]+[0]*7),np.array([0]*7+[n])]:
                r={f'n{i:03b}':c for i,c in enumerate(counts)}
                r.update(n=n,m=counts[1::2].sum(),T1=counts[1]+counts[3],T2=counts[1]+counts[5],
                    U1=counts[4]+counts[6],U2=counts[2]+counts[6])
                for charges in [[1,1,1],[1,7,13]]:
                    design=panel_risk.controls(r,charges,migration=True)
                    a,=[z for z in design if z['method']=='oracle_screen']
                    self.assertLessEqual(a['screen']+sum(charges[1:])*a['capacity'],n)
                    for q in design:
                        if q['method'].startswith(('twobatch','screen_')):
                            self.assertLessEqual(max(a['T1'],a['T2']),max(q['T1'],q['T2'])+1.e-13)


if __name__=='__main__':unittest.main()

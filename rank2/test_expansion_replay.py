"""Offline synthetic tests for the independent seven-task replay."""
from itertools import combinations
import unittest
import numpy as np

from rank2 import expansion_replay as replay


class Synthetic(unittest.TestCase):
    def test_pair_threshold(self):
        rng = np.random.default_rng(33133)
        g = ["u","u","a","b","b","b","c","d"]
        w,units = replay.weights(g)
        self.assertEqual(units.tolist(),[3,3,6,2,2,2,6,6])
        for _ in range(45):
            x = rng.integers(-4,5,size=(8,6)).astype(float)
            y = rng.integers(0,2,size=x.shape)
            by_cut = []
            for threshold in range(9):
                total = 0
                for r in range(len(y)):
                    for i,j in combinations(range(6),2):
                        dx = x[r,i]-x[r,j]
                        sign = np.sign(dx) if abs(dx)>threshold else 0
                        total += units[r]*int(sign==np.sign(y[r,i]-y[r,j]))
                by_cut.append(total)
            score,eps = replay.calibration(x,y,units)
            self.assertEqual(eps,by_cut.index(max(by_cut)))
            self.assertAlmostEqual(score,max(by_cut)/(units.sum()*15))
        np.testing.assert_allclose(w,units/units.sum())

    def test_registered_tie_and_sensitivity(self):
        mu = np.array([.4,.4+1.e-14,.9,.3,.9+1.e-14,.4,.3])
        self.assertEqual(replay.priority(mu).tolist(),[2,4,1,0,5,3,6])
        self.assertEqual(replay.tied_priority(mu).tolist(),[2,4,0,1,5,3,6])

    def test_menus_switch_rescue(self):
        # Four cases: S success lost, same-grade switch, successful rescue,
        # and a greater raw index that ties the incumbent and cannot displace it.
        order = np.array([1,2,0,4,3])
        x = np.array([[1,2,1,3,0],[1,2,2,3,0],[1,1,2,3,0],[1,2,0,2,2]])
        y = np.array([[0,1,0,0,0],[1,1,0,1,0],[0,0,0,1,0],[0,0,1,1,0]],float)
        u = replay.winners(order,x)
        self.assertEqual(u[:,3].tolist(),[1,1,2,1])
        self.assertEqual(u[:,-1].tolist(),[3,3,3,1])
        oracle = np.maximum.accumulate(y[:,order],axis=1)
        z,rec = replay.profile(order,x,y,np.full(4,.25),u,oracle)
        self.assertEqual(rec["events"]["rescue"],1)
        self.assertEqual(rec["events"]["switch"],.75)
        self.assertEqual(rec["events"]["damage_given_change"],1/3)
        self.assertEqual(rec["events"]["net_given_possible"],1/3)
        self.assertEqual(rec["events"]["headroom"],.25)
        self.assertEqual(rec["events"]["win"],.25)
        self.assertEqual(rec["events"]["loss"],.25)
        self.assertEqual(rec["events"]["flat"],.25)
        self.assertEqual(rec["events"]["points_lost"]-rec["events"]["points_gained"],0.)
        self.assertEqual(replay.measures(z)["S-A"].tolist(),[1.,0.,-1.,0.])

    def test_random_four(self):
        rng = np.random.default_rng(20098)
        for t in [4,6,9]:
            order = rng.permutation(t)
            x = rng.integers(4,size=(12,t))
            y = rng.integers(2,size=x.shape)
            for forced,value in enumerate(replay.random_four(x,y,order)):
                out = []
                for subset in combinations(order,4):
                    if forced and order[0] not in subset:
                        continue
                    out.append([z[max(subset,key=q.__getitem__)] for q,z in zip(x,y)])
                np.testing.assert_allclose(value,np.mean(out,axis=0))

    def test_shared_draws(self):
        old = ["b","d","f","z"]
        data = {
            "first":replay.compress(np.array(["a","b","b","c"]),np.array([[7.],[2.],[0.],[1.]])),
            "second":replay.compress(np.array(["g","f","a"]),np.array([[3.],[2.],[3.]])),
        }
        sim,count = replay.draws(old,data,count=213,seed=8745,block=7)
        self.assertEqual(count,dict(primary_total=4,reused=2,new=3))
        rng = np.random.default_rng(8745)
        base = rng.exponential(size=(213,4))
        new = rng.exponential(size=(213,3))
        for k,idx,y in [("first",(4,0,5),[7,1,1]),("second",(6,2,4),[3,2,3])]:
            w = np.column_stack([base,new])[:,idx]
            values = np.r_[np.mean(y),(w@y)/w.sum(1)]
            np.testing.assert_allclose(sim[k][:,0],values)
            got = replay.statistics(sim[k][:,0])
            np.testing.assert_allclose(got["ci"],np.quantile(values[1:],[.025,.975]))
            self.assertAlmostEqual(got["low05"],sorted(values[1:])[9])
            self.assertAlmostEqual(got["low01"],sorted(values[1:])[1])
        # No primary ID is needed. The full primary stream must still be consumed.
        m,_ = replay.draws(old,{"x":(["a","c"],np.eye(2))},count=213,seed=8745)
        rng = np.random.default_rng(8745)
        rng.exponential(size=(213,len(old)))
        expected = rng.exponential(size=(213,2))
        np.testing.assert_allclose(m["x"][1:],expected/expected.sum(1)[:,None])

    def test_reject_changed_commitment_or_summary(self):
        audit = replay.Checks()
        audit.check("example",[True,0.], [True,1.e-12])
        for x,y in [(1.,2.),("hashA","hashB"),(None,.5),([1],[1,2])]:
            with self.assertRaises((AssertionError,TypeError)):
                audit.check("bad",x,y)


if __name__=="__main__":
    unittest.main()

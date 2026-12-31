import unittest
import numpy as np
from rank2.transfer import run_both, PAIR, MIX, METHODS17
from rank2.panel import build
from rank2.replay import bank, METHODS

class TestMixed(unittest.TestCase):
    def setup(self):
        y=np.array([[0,0,0,0,0,0,0,0,1],[1,0,0,0,0,0,0,0,0],[0]*9])
        s=np.zeros((3,9,2))
        s[0,:,0]=y[0];s[1,:,1]=y[1]
        return build(y,s,[list('abcdefghi')]*3,('x','y'),['a']*3)
    def test_mixed(self):
        x=self.setup()
        perm=np.tile(np.arange(9),(3,1,1))
        b=bank(x,8,44,1,perm)
        before=b.costs.copy()
        z=run_both(b,48,1234,1000)
        np.testing.assert_array_equal(before,b.costs)
        np.testing.assert_array_equal(z[:,:,:-1],b.runs(48,1234,1000,METHODS))
        a=z[0,:,METHODS17.index(PAIR)];m=z[0,:,METHODS17.index(MIX)]
        self.assertTrue((a[:,1]==8).all() and .4<a[:,0].mean()<.6)
        self.assertTrue((m[:,0]==1).all() and (m[:,1]==4).all())
    def test_all_mixed_or_all_uniform(self):
        x=self.setup()
        b=bank(x,9,42,8)
        z=run_both(b,2,456,20,np.array([[0,1,0],[0,2,1],[2,2,2]]),methods=[PAIR])
        np.testing.assert_array_equal(z[:,:,0],z[:,:,1])

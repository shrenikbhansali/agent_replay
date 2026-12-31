import unittest
import numpy as np
from rank2.census import profile_check
from rank2.census_field import Field,cluster_trials
class Check(unittest.TestCase):
    def test_clusters(self):
        field=Field('test',np.zeros((6,4),int),np.zeros((6,4,2)),['a','b'],
            np.array([0,0,1,2,2,3]),np.array(['a']*3+['b']*3),{})
        z=cluster_trials(field,np.random.default_rng(100),32)
        np.testing.assert_allclose(z.sum(1),np.ones(32))
        np.testing.assert_allclose(z[:,0],z[:,1])
        np.testing.assert_allclose(z[:,3],z[:,4])
        np.testing.assert_allclose(z[:,0]+z[:,2],z[:,3]+z[:,5])
    def test_shape(self):
        self.assertEqual(profile_check(np.array([1.,.25,.75,.5])),.25)

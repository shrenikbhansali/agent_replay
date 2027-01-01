"""Small regression tests for the coverage reader. No external data."""
from pathlib import Path
import unittest
from joint_audit import audit,load,Q

class TestReader(unittest.TestCase):
    def setUp(self):
        self.data=load(Path(__file__).with_name('example.json'))

    def test_m7(self):
        for cap,expected,lo in [(True,'strict','1.659'),(False,'reversible','-1.221')]:
            if not cap: del self.data['coverage']
            result,proof=audit(self.data)
            self.assertEqual(audit(self.data,proof)[0],result)
            self.assertEqual(result['28']['status'],expected)
            gap=Q(result['28']['minimum_lead_pp']['PRM'])
            self.assertTrue(Q(lo)<gap<Q(lo)+Q('0.001'))
            proof['PRM']['bounds']['28'][0]='0'
            with self.assertRaises(ValueError): audit(self.data,proof)

    def test_zero(self):
        case=dict(t=3,f1=0,coverage=0,scope='exact',models={i:{'2':'0.00%'} for i in 'AB'})
        result,proof=audit(case)
        self.assertEqual(result['3']['status'],'boundary')
        self.assertEqual(result['3']['minimum_lead_pp'],dict(A='0',B='0'))
        self.assertEqual(audit(case,proof)[0],result)

    def test_infeasible(self):
        with self.assertRaises(ValueError):audit(dict(self.data,coverage='1/3'))
        self.data['models']['PRM']['32']='0.00%'
        with self.assertRaises(ValueError):audit(self.data)

if __name__=='__main__':
    unittest.main()

from rank2.reader import *
from itertools import permutations,product
import unittest
import copy
class Reader(unittest.TestCase):
    def test_small(self):
        for t in (4,6):
            y=[0,1]*(t//2)
            rows=sorted(set(permutations(y)))
            actual=[[sum(v*w for v,w in zip(row,weights(t,k))) for k in range(2,t+1)] for row in rows]
            table=dict(t=t,models=list(map(str,range(len(rows)))),f1='1/2',indices=[2,t],
                 display=[[round(10000*v[k-2]) for k in [2,t]] for v in actual])
            proof=interval(table)
            result=decisions(table,proof)
            values=verify(table,proof)
            for row,intervals in zip(actual,values):
                for v,(l,h) in zip(row,intervals):self.assertTrue(l<=v<=h)
            for a,col in zip(result['chosen'],zip(*actual)):
                self.assertLessEqual(max(col)-col[a['choice']],Q(a['worst']))
            fake=copy.deepcopy(proof)
            fake[-1][-1][1]['bound']='-1'
            self.assertRaises(AssertionError,verify,table,fake)
    def test_identical(self):
        table=dict(t=5,models=['zzz','aaa'],f1='1/2',indices=[2,5],display=[[5000,5000]]*2)
        r=decisions(table,interval(table))
        self.assertTrue(all(d['choice']==1 for d in r['chosen']))
        self.assertEqual(r['common'],[1,0])
        self.assertEqual(r['two'],1)
        self.assertEqual(r['linear']['choices'],[1]*4)

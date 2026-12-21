"""No data required. Synthetic tasks mimic wave collection and validation."""
import unittest
from unittest.mock import patch
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import wili_stage as w


class WiLITest(unittest.TestCase):
    @patch('wili_stage.digest',return_value='test')
    def test_dispatch(self,_):
        gen=np.random.default_rng(7921)
        key=gen.integers(0,2,size=w.TOTAL)
        errs=gen.random((3,w.TOTAL))<np.repeat([.0,.007,.1,.5],w.N)
        for prices in [[1,1,1],[1,7,13],[1,6,10]]:
            results=[]
            for task in range(4):
                y,u,v=errs[:,w.table(task)]
                results.append(w.batches.audit(w.N,lambda ids:y[ids],[lambda ids:u[ids],lambda ids:v[ids]],
                       np.random.default_rng([w.SEED,3,task]),4,prices[1:]))
            state=w.fresh()
            for wave in range(1,6):
                query,obj=w.query(wave,prices,state,key)
                for tag,n in obj['count'].items():
                    a=int(tag[1]);idx=query[tag]
                    self.assertEqual(len(idx),n)
                    self.assertTrue(np.all(state['pred'][a,idx]<0))
                    state['pred'][a,idx]=key[idx]^errs[a,idx]
            self.assertTrue(np.all(state['pred']>=0))
            for rec,r in zip(obj['est'],results,strict=True):
                self.assertEqual(rec['branch'],r.branch)
                self.assertEqual(rec['cost'],r.cost)
                self.assertEqual(rec['rounds'],r.rounds)
                for i in range(2):
                    self.assertAlmostEqual(rec[f't{i+1}'],r.fraction[i],places=12)

if __name__=='__main__':unittest.main()

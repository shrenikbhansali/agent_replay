"""Exercise all five treated and untreated arms without accessing any real data."""
import os,tempfile,unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
import numpy as np
from rank2 import helm_score as h

class TestSuite(unittest.TestCase):
    def test_restart(self):
        rng=np.random.default_rng(884)
        lens=rng.integers(1,25,size=184)
        x=dict(tokens=rng.integers(1,15,lens.sum()),offset=np.r_[0,lens.cumsum()],
               ref=rng.integers(0,len(lens),size=(120,31)))
        x['raw']=lens[x['ref']]
        z=dict(rows=24,tokenizer=dict(pad=0),
               cells={k:dict(distinct=len(np.unique(x['ref'][ix]))) for k,ix in h.e.rows(x,24).items()})
        def toy(tag,model,inp,config,ids,native):
            assert (not native) or len(ids)==1
            return np.column_stack([ids,np.full(len(ids),.8 if tag=='ms24' else 0.)]).astype(np.float32)
        for tag in ('ms24','q4'):
            with (tempfile.TemporaryDirectory() as tmp,patch.object(h,'BLOCK',1),
                  patch.object(h,'forward',toy),patch.dict(os.environ,SLURM_JOB_ID='toy')):
                p,steps,samples=h.schedule(tag,x,z)
                model=SimpleNamespace(config=SimpleNamespace(vocab_size=100))
                def run(m=None,start=0,stop=None):
                    return h.run(tag,m,start,stop,x,z,p,steps,samples,Path(tmp))
                run(model,1)
                with self.assertRaises(AssertionError):run()
                run(model,0,1)
                scores,rec=run()
                self.assertEqual(run()[1],rec)
                self.assertEqual(set(scores),set(h.e.SUITES))
                self.assertEqual(len(rec['files']),p['blocks']+5)
                for k,i in h.e.rows(x,24).items():
                    self.assertTrue(np.array_equal(scores[k][0],x['ref'][i]))
                    self.assertEqual('mean_mass' in rec['cells'][k],tag=='ms24')
                    self.assertEqual(rec['cells'][k]['parity']['changed'],0)
                (Path(tmp)/'native_cw.npz').unlink()
                with self.assertRaises(AssertionError):run()
                with self.assertRaises(AssertionError):
                    h.run(tag,None,1,2,x,z,dict(p,tokens=0),steps,samples,Path(tmp))
if __name__=='__main__':unittest.main()

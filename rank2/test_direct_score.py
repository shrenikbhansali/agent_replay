"""Small offline test of the two forward paths, block restart and negative controls."""
import os,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from rank2 import direct_score as d

class Score(unittest.TestCase):
    def test_resume(self):
        import torch
        torch.manual_seed(719303)
        class Dummy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lm_head=torch.nn.Linear(8,20)
                self.word=torch.nn.Embedding(20,8)
                self.config=SimpleNamespace(vocab_size=20)
            def model(self,input_ids,use_cache=False):
                return SimpleNamespace(last_hidden_state=self.word(input_ids).cumsum(1))
            def forward(self,input_ids,**kw):
                return SimpleNamespace(logits=self.lm_head(self.model(input_ids).last_hidden_state[:,-1:]))
        model=Dummy().eval()
        rng=np.random.default_rng(4)
        lengths=rng.integers(2,14,size=80)
        x=dict(tokens=rng.integers(0,20,size=sum(lengths)),offset=np.r_[0,lengths.cumsum()],
               ref=np.arange(80).reshape(8,10))
        z=dict(tokenizer=dict(pad=0,labels=[[1,2],[4,5]]))
        steps=[np.array(k).tolist() for k in np.arange(80).reshape(20,4)]
        p=dict(rows=80,blocks=5)
        with (tempfile.TemporaryDirectory() as tmp,torch.inference_mode(),
              patch.object(d,'setup',return_value=(p,x,z,steps)),patch.object(d,'BLOCK',4),
              patch.object(d,'RESULT',Path(tmp)),patch.dict(os.environ,SLURM_JOB_ID='synthetic')):
            d.process('q314','mmlupro',model,2,5)
            with self.assertRaises(AssertionError):d.process('q314','mmlupro')
            d.process('q314','mmlupro',model,0,2)
            sc,rec=d.process('q314','mmlupro')
            again,other=d.process('q314','mmlupro')
            self.assertEqual(rec,other)
            self.assertTrue(np.array_equal(sc,again))
            self.assertEqual(sc.shape,(8,10,2))
            path=Path(tmp)/'q314/mmlupro/part0003.npz'
            with np.load(path) as a:
                modified=dict(a)
            modified['value'][0,0]=772
            np.savez(path,**modified)
            with self.assertRaises(AssertionError):d.process('q314','mmlupro')
if __name__=='__main__':unittest.main()

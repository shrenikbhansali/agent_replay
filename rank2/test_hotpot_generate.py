import json,os,tempfile,unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from rank2 import hotpot_generate as g


class TestGeneration(unittest.TestCase):
    def setUp(self):
        self.meta=dict(pad=1,eos=[1,9],limit=200,vocab=10)
        self.data=dict(tokens=np.array([1,2,2,3,9]),offset=np.array([0,2,5]))

    def test_mask(self):
        x,y=g.pad(self.data,[1,0],self.meta)
        self.assertEqual(x.tolist(),[[2,3,9],[1,1,2]])
        self.assertEqual(y.tolist(),[[1,1,1],[0,1,1]])

    def test_termination(self):
        o=g.trim(np.array([[1,1,1],[8,7,9],[8,1,1]]),self.meta)
        self.assertEqual(g.valid([0,1,2],o,self.meta).tolist(),[1,3,2])
        self.assertEqual(o[:,:3].tolist(),[[1,-1,-1],[8,7,9],[8,1,-1]])
        noend=g.trim(np.full((1,g.MAX_NEW),2),self.meta)
        self.assertEqual(g.valid([0],noend,self.meta).item(),g.MAX_NEW)
        self.assertRaises(AssertionError,g.trim,np.array([[8,9,6]]),self.meta)
        self.assertRaises(AssertionError,g.trim,np.array([[8,7,6]]),self.meta)

    def test_recover(self):
        o=g.trim(np.array([[1,1],[8,9]]),self.meta)
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,SLURM_JOB_ID="3"):
            f=Path(d)/"data.npz"
            g.marker(f.parent,{"mode":"c"})
            g.marker(f.parent,{"mode":"c"})
            self.assertRaises(AssertionError,g.marker,f.parent,{"mode":"q"})
            g.commit(f,[7,5],o,"k",self.meta,6)
            v,job,cost=g.load(f,[7,5],"k",self.meta)
            self.assertTrue(np.array_equal(v,o))
            self.assertEqual((job,cost),("3",6))
            self.assertRaises(AssertionError,g.load,f,[5,7],"k",self.meta)
            self.assertRaises(AssertionError,g.load,f,[7,5],"m",self.meta)
            self.assertRaises(FileExistsError,g.commit,f,[7,5],o,"k",self.meta,2)

    def test_plans(self):
        data=np.cumsum([0]+[9,1350,62,410,123,35,3067,900]*190)
        for tag in g.m.TASKS:
            blocks,check=g.inp.plans(tag,data)
            self.assertEqual(len(set(check)),g.inp.NATIVE)
            self.assertEqual(len(list(g.names(blocks,check))),len(blocks)+1)
            a,b=g.inp.limits(tag)
            for bb in blocks:
                for ids in bb:
                    self.assertLessEqual(len(ids),a)
                    self.assertLessEqual(len(ids)*(max(np.diff(data)[ids])+g.MAX_NEW),b)


if __name__=="__main__":
    unittest.main()

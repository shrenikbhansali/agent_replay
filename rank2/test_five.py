"""Synthetic tests for exploratory LLMRouterBench sensitivity. No real scores."""
import json,os,tempfile
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
import unittest
import numpy as np
from rank2 import five_assess as a, five_score as f, five_encode as e
from rank2 import admission_five as study, expansion as ex
from rank2.identity_data import Table
from rank2.identity_fit import fit
from rank2.mt_inference import Resampling


class TestFive(unittest.TestCase):
    def test_trial(self):
        rng=np.random.default_rng(881)
        names=list(map(str,range(40,60)))
        def sample(side):
            n=23
            ids=np.array([side+str(i) for i in range(n)])
            g=ids.copy()
            g[3:5]=ids[2]
            grades=(rng.random((n,20))<np.linspace(.08,.96,20)).astype(float)
            def draw(tags):
                scores=rng.integers(-1,3,size=(n,20,len(tags))).astype(float)
                return Table("rbench/bbh","bbh",names,tags,ids,g,scores,grades)
            return draw(["l1","q17","q4","tulu"]),draw(a.TAGS)
        hist,dh=sample("a")
        future,df=sample("b")
        base=Resampling({"task":future},draws=72)
        seq=ex.order(hist)
        result,record=study.panel(dh,df,seq,base)
        subset=a.clipped(dh,df,np.ones(len(future.ids),bool),seq,result["choices"],base)
        a.check_original(subset["statistics"],{k:result["statistics"][k] for k in subset["statistics"]})
        self.assertIsNone(a.clipped(dh,df,np.zeros(len(future.ids),bool),seq,result["choices"],base))
        baseline,_=study.panel(hist,future,seq,base)
        panel,values,raw=a.evaluate(hist,future,dh,df,base,None,None,rng.random(len(df.ids))>.3)
        self.assertEqual(raw,baseline)
        for tag in ("Pair","Full","mean"):
            name=tag+"/raw/S/value"
            self.assertAlmostEqual(raw["statistics"][name]["estimate"]+100*values["direct-rm/"+name][0],
                                   panel["statistics"][name]["estimate"])
        json.dumps(panel,allow_nan=False)

    def test_store(self):
        rng=np.random.default_rng(273)
        lengths=rng.integers(12,77,size=300)
        x=dict(tokens=np.ones(sum(lengths),int),offset=np.r_[0,lengths.cumsum()],ref=np.arange(300).reshape(15,20))
        tag="q314"
        task="bbh"
        def score(model,inputs,config,ids,native=False):
            values=np.asarray(ids,dtype=float)/10
            return np.column_stack((values,np.full_like(values,.8))).astype("f4")
        with tempfile.TemporaryDirectory() as name,patch.object(f.d,"BLOCK",2),patch.object(f.d,"score",score),patch.dict(os.environ,SLURM_JOB_ID="111"):
            fake=Path(name)/"manifest.json"
            fake.write_text("fake")
            z=dict(tokenizer={},schedule={task:e.schedule(x,tag)})
            model=SimpleNamespace(config=SimpleNamespace(vocab_size=3))
            with patch.object(f,"FOLDER",Path(name)/"scores"),patch.object(e,"manifest",return_value=fake),patch.object(e,"load",return_value=(x,z)):
                f.process(tag,task,model,0,1)
                with self.assertRaises(AssertionError):
                    f.process(tag,task)
                f.process(tag,task,model,1,z["schedule"][task]["blocks"])
                data,report=f.process(tag,task)
                self.assertEqual(data.shape,(15,20,2))
                self.assertAlmostEqual(report["parity"]["pearson"],1.)
                np.testing.assert_allclose(data[:,:,0]*10,x["ref"],atol=1.e-4)
                fake.write_text("altered")
                with self.assertRaises(AssertionError):
                    f.process(tag,task)


if __name__=="__main__":
    unittest.main()

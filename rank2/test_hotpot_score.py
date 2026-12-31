"""Six conditions, two immutable banks, duplicate outputs and block recovery."""
from contextlib import redirect_stdout
from io import StringIO
import json,os,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from rank2 import hotpot_encode as e, hotpot_score as s
from rank2.test_span_pipeline import Tokenizer


class TestCross(unittest.TestCase):
    def prepare(self,t,tag):
        n=13
        bank={"questions":[f"question {j}" for j in range(n)],"r":["real"]*n,"e":["real"]+["other"]*(n-1)}
        gen={k:[["",k,"D","D"]+[str(j)for j in range(4)] for _ in range(n)]for k in "co"}
        with patch.object(e,"assemble",return_value=gen),t.open("wb") as f:
            sources=e.merge(bank,f)
        lines=[json.loads(q) for q in t.read_text().splitlines()]
        self.assertEqual(len(lines),6*n)
        for j,(q,a) in enumerate(lines):
            self.assertEqual(a,gen["c" if j<3*n else "o"][j%n])
            self.assertEqual(q,lines[(j+3*n)%(6*n)][0])
        x,token=e.lm.tokenize(tag,Tokenizer(tag),t,e.GOAL)
        z=dict(tag=tag,systems=e.SYSTEMS,order=e.SUITES,goal=e.lm.hexsum(e.GOAL),token=token,
               sources=sources,rows=n,overlap=e.overlap(x,n),cells=e.cells(x,n),
               tokenizer=dict(labels=[[4],[5]],pad=1))
        self.assertEqual(z["overlap"]["pairs"]["crce"]["equal_positions"],8)
        self.assertEqual(z["overlap"]["pairs"]["cqoq"]["equal_positions"],n*7)
        e.validate(x,z)
        return x,z

    def test_replay(self):
        def score(m,x,c,ids,native):
            return np.column_stack((np.asarray(ids,float)+.1,np.ones(len(ids)))).astype(np.float32)
        model=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=10000,vocab_size=180000))
        with tempfile.TemporaryDirectory() as td,patch.dict(os.environ,SLURM_JOB_ID="43"),\
             patch.object(s.d,"score",side_effect=score) as scorer,patch.object(s,"BLOCK",3),\
             redirect_stdout(StringIO()):
            for tag in e.TAGS:
                x,z=self.prepare(Path(td)/"toy.jsonl",tag)
                folder=Path(td)/tag
                plan,batch,sample=s.schedule(tag,x,z)
                self.assertEqual(sum(map(len,sample.values())),288)
                job=lambda m,lo,hi:s.run(tag,m,lo,hi,x,z,plan,batch,sample,folder)
                job(model,0,1)
                cnt=scorer.call_count
                job(model,0,1)
                self.assertEqual(cnt,scorer.call_count)
                self.assertRaises(AssertionError,job,None,0,None)
                job(model,1,None)
                scores,receipt=job(None,0,None)
                self.assertEqual(set(scores),set(e.SUITES))
                self.assertEqual(receipt["jobs"],["43"])
                self.assertTrue(np.array_equal(scores["ce"][0][0],scores["cr"][0][0]))


if __name__=="__main__":unittest.main()

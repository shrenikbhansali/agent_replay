"""Synthetic test of the frozen SQuAD end-to-end analysis. No data access."""
import json
from types import SimpleNamespace
import unittest
import numpy as np
from rank2 import span_panel as p, span_fit as f, span_assess as a, check_span as c


def toy(n=66):
    rng=np.random.default_rng(2009)
    groups=np.array(["article_%d"%(i//5) for i in range(n)])
    hist=np.arange(n)<25
    labels=rng.integers(0,6,size=(n,10))
    labels[0]=labels[25]=0
    labels[1]=labels[26]=np.arange(10)%2
    answers=[["item "+str(j) for j in row] for row in labels]
    rows=[SimpleNamespace(answers=v) for v in answers]
    refs=[["item "+str(i%3),"item "+str(i%5).upper()] for i in range(n)]
    labels=p.labels(rows)
    def dictionary(fun):
        return {tag:{arm:fun() for arm in p.ARMS} for tag in p.TAGS}
    scores=dictionary(lambda:rng.integers(-3,4,size=(n,10)).astype(float))
    lengths=dictionary(lambda:rng.integers(50,200,size=(n,10)))
    slots=dictionary(lambda:np.arange(10*n).reshape(n,10))
    panel=p.Panel(rows,groups,hist,np.arange(n)%3!=0,labels,scores,lengths,slots)
    y=np.array([[p.metric.score(s,r) for s in row] for row,r in zip(answers,refs)])
    grades={"em":y[:,:,0],"f1":y[:,:,1]}
    p.validate_grades(labels,grades)
    return panel,grades,answers,refs


class TestPipeline(unittest.TestCase):
    def test_all(self):
        panel,y,answers,refs=toy()
        held={k:x[~panel.history] for k,x in y.items()}
        hist={k:x[panel.history] for k,x in y.items()}
        plan,parts=f.prepare(panel,hist)
        frozen=json.loads(json.dumps(plan,allow_nan=False))
        self.assertEqual(frozen,plan)
        again,_=f.prepare(panel,hist,frozen["routing"])
        self.assertEqual(again,plan)
        result=a.analyze(panel,held,parts,frozen,128)
        check=c.span_replay.replay(answers,refs,panel.groups,panel.history,panel.full,panel.scores)
        n,err=c.comparison({"panels":result},check,frozen["order"],frozen["history_em"])
        self.assertGreater(n,1000)
        self.assertLess(err,1.e-10)
        json.dumps(result,allow_nan=False)
        for arm in p.ARMS:
            values=result["full"]["em"]["route"][arm]
            self.assertEqual(values["families"]["operational"]["count"],751)
            self.assertEqual(values["families"]["order_optimized"]["count"],64)
            self.assertEqual(values["families"]["allocation"]["count"],737)
            self.assertAlmostEqual(values["events"]["eligible"]["point"],
                values["events"]["admit/rate"]["point"]+values["events"]["review/rate"]["point"])

    def test_gates(self):
        v={k:dict(low05=.4,point=1.,delete=[.1,2.3]) for k in p.TARGETS}
        self.assertTrue(all(s["substantial"] for s in a.decisions(v).values()))
        v["ieb"]["low05"]=0
        self.assertFalse(a.decisions(v)["interaction"]["passed"])
        self.assertFalse(a.decisions(v)["admission"]["tested"])
        v["eq10"]["low05"]=-1.e-5
        self.assertFalse(any(s["passed"] for s in a.decisions(v).values()))

    def test_group_weight_and_priority(self):
        y=np.array([[0,1,0],[0,1,0],[1,0,1]])
        y=np.pad(y,((0,0),(0,7)))
        groups=np.array(["A","A","B"])
        mu=p.fractions(y,groups)
        self.assertEqual(mu[0],mu[1])
        self.assertEqual(list(p.sorted_ids(mu)),list(range(10)))
        t=a.Intervals(groups,64)
        z=t.summarize({"mean":y[:,0]})["mean"]
        self.assertAlmostEqual(z["point"],50.)
        self.assertAlmostEqual(z["pooled"],100/3)
        self.assertAlmostEqual(z["se"],50.)
        self.assertEqual(z["delete"],[0,100])


if __name__=="__main__":
    unittest.main()

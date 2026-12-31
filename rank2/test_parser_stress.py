"""Purely synthetic checks. No archive, forecast, assessment or judge inputs."""
from itertools import product
import json
import unittest
from unittest.mock import patch

import numpy as np

from rank2 import parser_stress as ps


class LiteralAudit(unittest.TestCase):
    def test_kor_exact_only(self):
        good = ps.check_slot("korbench","Steps\nAnswer: [[A5]].","[[A5]]","A5")
        self.assertEqual(good,ps.Check(1,"exact_target",True,True))
        for answer in ("[[a5]]", "[[A4]]", "A5", "$[A5]$", "[[A5]]\n[[A5]]",
                       "[[A5]] because...", "Assume [[A5]]","[[[A5]]]", "[[A5]] or [[B6]]"):
            self.assertIsNone(ps.check_slot("korbench",answer,"A5","A5").alt)
        for target in ("NULL", "None","", "X,Y","X or Y","a\nb"):
            self.assertIsNone(ps.check_slot("korbench","[["+target+"]]",target,"foo").alt)
        q = ps.check_slot("korbench","[[Q]]","Q","[[B]]")
        self.assertEqual((q.alt,q.signature,q.prediction_matches),(1,False,False))

    def test_fin_exact(self):
        cases = [(r"$\boxed{1,234.00}$","1234"),(r"\boxed{-.5}","-0.50"),
                 (r"Final answer: \boxed{\text{NO}}.","no"),
                 (r"\[\boxed{\$2.00}\]","$2"),(r"\boxed{5\%}","5%")]
        for answer,truth in cases:
            self.assertEqual(ps.check_slot("finqa",answer,truth,None).alt,1)
        self.assertEqual(ps.check_slot("finqa",r"\boxed{yes}","No",None).alt,0)

    def test_fin_separation_and_signature(self):
        x = ps.check_slot("finqa",r"\boxed{0.10}","0.40","0.10")
        self.assertEqual(x,ps.Check(0,"separated_number",True,True))
        x = ps.check_slot("finqa",r"\boxed{0.10}","0.40","0.40")
        self.assertEqual(x,ps.Check(0,"separated_number",False,False))
        self.assertEqual(ps.check_slot("finqa",r"\boxed{-4.1}","4.1",None).alt,0)
        self.assertEqual(ps.rounded_first("1,234.56"),"1.0")
        self.assertEqual(ps.rounded_first("-2.5"),"-2.0")
        self.assertIsNone(ps.rounded_first("nine"))

    def test_fin_uncertainty(self):
        for literal,key in [("0.5","0.48"),("105.00","104.00"),("0.10","10"),
                            ("3","3000"),("0","1000"),("2%","2"),("$10","10"),
                            ("1000","1,0,00"),("1e3","1000"),("1/4","0.25"),
                            ("10 million","10"),("5","yes"),("$$4","4"),
                            ("0.25","0.25 or 25%"),("2+2","4"),("4","-"),
                            ("2","2\n3"),("23","2"+"0"*200)]:
            x = ps.check_slot("finqa",r"\boxed{"+literal+"}",key,None)
            self.assertIsNone(x.alt,(literal,key,x))

    def test_format_safety(self):
        for answer in (None,"","Generation failed: ...\n"+r"\boxed{1}",r"Maybe \boxed{1}",
                       r"\boxed{1}\boxed{1}",r"\boxed{__import__('sys').exit(9)}",
                       r"\boxed{1} or 2",r"\boxed{1",r"\boxed{1}}",r"\boxed{1}[[1]]",
                       "<think>\n"+r"\boxed{1}", "a"*ps.LIMIT+"\n"+r"\boxed{1}"):
            self.assertIsNone(ps.check_slot("finqa",answer,"1","1").alt)
        self.assertIsNone(ps.check_slot("finqa",r"\boxed{1}",None,"1").alt)
        with self.assertRaises(ValueError):
            ps.check_slot("other","1","1","1")


class Sensitivity(unittest.TestCase):
    def test_brute_bounds(self):
        rng = np.random.default_rng(7)
        for _ in range(60):
            c = np.array([[1,-1],[-2,2],[0,0]])
            y = rng.integers(2,size=c.shape)
            free = rng.integers(2,size=c.shape).astype(bool)
            baseline = int((c*y).sum())
            values,slots,rows = [],[],[]
            for bits in product((0,1),repeat=int(free.sum())):
                z = y.copy()
                z[free] = bits
                v = int((c*z).sum())
                values.append(v)
                if baseline*v<=0:
                    slots.append(int((z!=y).sum()))
                    rows.append(int((z!=y).any(axis=1).sum()))
            obs = ps.stress(c,y,free,4)
            self.assertEqual(obs["lower"],25*min(values))
            self.assertEqual(obs["upper"],25*max(values))
            self.assertEqual(obs["min_slots_to_erase"],min(slots,default=None))
            self.assertEqual(obs["min_rows_to_erase"],min(rows,default=None))

    def fixture(self,task):
        grades = np.array([[1,1],[1,0],[0,1]])
        flags = [[ps.Check(x,"literal",True,True) for x in vals] for vals in
                 [[0,0],[None,0],[1,None]]]
        return ps.audit(task,grades,flags,["g","g","h"],
                        dict(H=[0,0,0],S=[0,0,0],A=[1,1,0]))

    def test_impact_and_cancellation(self):
        r = self.fixture("finqa")
        json.dumps(r,allow_nan=False)
        self.assertEqual(r["counts"]["disputed"],3)
        self.assertEqual(r["counts"]["narrow"],2)
        self.assertEqual(r["selected"]["S"]["parsed"],2)
        d = r["statistics"]["S-A"]
        self.assertEqual([d["archive"],d["hybrid"],d["narrow"]],[25.,25.,25.])
        self.assertEqual(d["unchanged_despite_dispute"],1)
        self.assertEqual(d["active"]["slots"],4)
        self.assertEqual(d["fully_parsed_active_rows"],1)
        self.assertEqual(d["bounds"]["unrestricted"]["upper"],50.)
        self.assertEqual(d["bounds"]["disputed"]["lower"],0.)
        self.assertEqual(d["bounds"]["trust_parses"]["lower"],0.)
        self.assertEqual(r["statistics"]["S"]["narrow"],25.)
        self.assertEqual(r["statistics"]["S"]["hybrid"],75.)
        for b in r["statistics"]["S-H"]["bounds"].values():
            self.assertEqual([b["lower"],b["upper"]],[0.,0.])

    def test_task_weighting(self):
        p = {k:dict(assessment=self.fixture(k)) for k in ps.TASKS}
        def summary(w):
            return dict(statistics={k:dict(estimate=w*r["archive"])
                          for k,r in p["finqa"]["assessment"]["statistics"].items()})
        result = ps.combine(p,dict(five=summary(.4),three=summary(0)))
        self.assertEqual(result["S-A"]["archive"],10.)
        self.assertEqual(result["S-A"]["bounds"]["disputed"]["lower"],0.)
        self.assertEqual(result["H"]["hybrid"],30.)
        with self.assertRaises(AssertionError):
            ps.combine(p,dict(five=summary(1),three=summary(0)))

    def test_frozen_action_hash(self):
        scores = np.array([[0,3,2,1,3],[4,1,3,1,2]])
        paths = np.array([[3,4,4,4,4],[3,4,2,2,0]],dtype="<i4")
        f = dict(order=[3,4,2,1,0],hashes={"Pair":ps.sha(paths.tobytes())})
        chosen = ps.winners(f,scores)
        self.assertEqual(chosen["A"].tolist(),[4,0])
        self.assertEqual(chosen["S"].tolist(),[4,2])
        scores[0,1] += 1
        with self.assertRaises(AssertionError):
            ps.winners(f,scores)

    def test_source_alignment(self):
        names = sorted(map(str,range(20)))
        g = ps.sha(b"origin")
        h = ps.sha(("acl-ranking-llmrouterbench-0"+g).encode())[0]<"8"
        rec = dict(rows=1,groups=1,systems=names,common=names,mapping="map",sha="bank")
        bank = dict(job="synthetic",suites=dict(korbench=rec))
        row = dict(index=8,raw_output="x</think> [[A]]",ground_truth="A",prediction="A",
                   origin_query=" ORIGIN ",prompt="P",score="0")
        cols = [[row.copy()] for _ in names]
        y = np.zeros((int(h),20),dtype="<f8")
        lock = dict(systems=names)
        for name,active in [("history",h),("future",not h)]:
            items = [(ps.sha(b"korbench/3"),"rbench:"+g)] if active else []
            lock[name] = dict(n=int(active),groups=int(active),items=ps.sha(repr(items).encode()))
        lock["history"]["labels"] = ps.sha(y.tobytes())
        # Exact bank match on row index 3, with a deliberately conflicting target.
        cols[0][0]["ground_truth"] = "B"
        def fake_file(path,pin):
            if pin=="map":
                return json.dumps(dict(used=[3],groups=[g])).encode()
            return json.dumps(["P",["[[A]]"]*20]).encode()
        def fake_column(stage,task,name):
            return [None]*3+cols[names.index(name)]
        with patch.object(ps,"verified",fake_file),patch.object(ps,"records",fake_column):
            y,z,groups,history = ps.parse("korbench",bank,{},lock)
            self.assertEqual(history.tolist(),[h])
            self.assertTrue(all(c.reason=="missing_or_nonshared_target" for c in z[0]))
            cols[0][0]["ground_truth"] = "A"
            self.assertTrue(all(c.alt==1 for c in ps.parse("korbench",bank,{},lock)[1][0]))
            cols[0][0]["raw_output"] = "[[A ] ]"
            with self.assertRaises(AssertionError):
                ps.parse("korbench",bank,{},lock)


if __name__=="__main__":
    unittest.main()

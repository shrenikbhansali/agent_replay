"""Synthetic end-to-end adapter check on a public fixture, no archive reads."""
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from rank2 import hotpot_secondary as h
from rank2.test_hotpot_trial import sample,p,fit


class Adapter(TestCase):
    def test_controls(self):
        b,x,grade=sample()
        x["e_passages"]=np.repeat("text",len(x["groups"]))
        train,test=[p.take(x,side) for side in (b.history,~b.history)]
        with patch.object(p.grade,"grades",side_effect=grade),patch.object(p,"LOCK",p.ROOT/"rank2/test_hotpot_trial.py"):
            hist=p.grades(train,True)["em"]
            primary,actions=fit.fit(train,test,hist)
            lock,private=h.prepare((train,test,hist,actions))
            self.assertEqual(lock["order"],primary["order"])
            self.assertEqual(json.loads(json.dumps(lock,allow_nan=False)),lock)
            scores=p.grades(test,False)
        report=h.exclude(private,scores,draws=64)
        self.assertEqual(set(report["panels"]),set(h.EXCLUDE))
        self.assertEqual(json.loads(json.dumps(report,allow_nan=False)),report)
        echo=h.corroborate(private,scores,draws=64)
        self.assertEqual(set(echo["panels"]),set(h.ECHO))
        self.assertEqual(json.loads(json.dumps(echo,allow_nan=False)),echo)
        self.assertEqual(echo["panels"]["or"]["bootstrap"],"multinomial")
        for cell in h.EXCLUDE:
            win=actions[0][cell+"8"]
            y=scores["em"]["answers"].reshape(len(win),-1)
            expected=float(np.take_along_axis(y,win,axis=1).mean())
            self.assertAlmostEqual(report["panels"][cell]["em"]["stats"]["8/e"]["mean"],expected)
            cost=lock["cost"][cell]["8"]["e"]
            self.assertEqual(cost["verdicts"],8)

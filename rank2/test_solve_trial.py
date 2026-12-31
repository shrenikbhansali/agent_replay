"""End-to-end synthetic guardrails for the solve-versus-verdict follow-up."""
import json
import unittest
from unittest.mock import patch
from fractions import Fraction
import numpy as np

from rank2 import solve_trial as tr
from rank2.test_echo import fixture


def sample(seed,n,k):
    raw,d,y=fixture(seed,n,k)
    scores={"q":-raw.scores,"e":raw.scores,"b":raw.scores[:,:,::-1]}
    direct={arm:raw.direct[:,ix] for arm,ix in (("q",[2,0,1]),("e",[0,1,2]),("b",[1,2,0]))}
    truths={arm:d[:,ix].astype(float) for arm,ix in (("q",[2,0,1]),("e",[0,1,2]),("b",[1,2,0]))}
    info=dict(groups=raw.groups,answers=raw.answers,scores=scores,direct=direct,
              passages=np.array(raw.passages),mask=np.ones(n,bool),uncut=np.arange(n)>0,
              grades={"quasi_exact_match":y.astype(float)})
    picked={}
    for width in (4,k):
        p=picked[width]={"learned":np.zeros(n,int)}
        for arm in direct:
            p["max/"+arm]=scores[arm][:,:,:width].argmax(2)
            p["full/"+arm]=p["max/"+arm].copy()
    return info,picked,truths


class Integrated(unittest.TestCase):
    def test_weights(self):
        groups=np.array([0,0,0,1,1,2,2,2,2])
        y=np.eye(len(groups),3,k=-1,dtype=int)
        r=tr.d.reliability(groups,y)
        self.assertEqual(r,[Fraction(1,9),Fraction(1,9),Fraction(1,6)])
        self.assertTrue(np.allclose(np.array(r,float),tr.d.weights(groups)@y))
        self.assertEqual(tr.d.vote(np.array([["x","x","b"]]),str,r).tolist(),[0])
        self.assertEqual(tr.d.vote(np.array([["b","x","x"]]),str,[2,1,1]).tolist(),[0])

    def test_assessment(self):
        train,_,history=sample(31,75,10)
        test,picks,yd=sample(42,43,10)
        rates=tr.d.reliability(train["groups"],train["grades"]["quasi_exact_match"])
        norm=tr.normalizer("nq")
        actions={}
        for key,mask in tr.domains("nq",test).items():
            actions[key]=tr.d.proposal(tr.take(test,mask),tr.filtered(picks,mask),"e",norm)
        echoes={arm:tr.d.echo_fit(train,test,train["grades"]["quasi_exact_match"],history,
                                   arm,norm,rates) for arm in "eq"}
        with patch.object(tr.d,"DRAWS",32):
            private=(test,picks,actions,echoes)
            direct={"quasi_exact_match":yd}
            other=tr.corroborate("nq",private,direct)
            full=tr.compare("nq",private,direct)
        for a in other,full:
            self.assertEqual(json.loads(json.dumps(a,allow_nan=False)),a)
        z=full["panels"]["primary"]["metrics"]["quasi_exact_match"]
        self.assertAlmostEqual(z["direct"]["10/max/e-solve/e"]["mean"],
                               z["exclusion"]["10/e-solve_e"]["mean"])
        self.assertEqual(full["panels"]["uncut"]["n"],42)

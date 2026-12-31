"""Synthetic integration of both implementations, without archive access."""
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from rank2 import test_check_hotpot as alt, hotpot_assess as trial
from rank2.hotpot_assess import d,fit,p


def sample():
    b,refs=alt.fixture()
    n=len(refs)
    answers=b.answers[:,:16].reshape(n,2,8).transpose(0,2,1)
    direct=np.repeat(b.answers[:,16:,None],3,axis=2)
    changed=np.zeros((n,3),dtype=bool)
    changed[3,1]=True
    pairs=np.repeat(direct[:,0,:,None],2,axis=2)
    pairs[3,1,1]="alternative"
    scores={(z,t):np.stack([b.scores[g+z][:,:,j] for g in p.MODES],axis=2)
             for j,t in enumerate(p.TAGS) for z in p.ARMS}
    cost={}
    for k in b.scores:
        for t in p.TAGS:
            cost[k,t,"tokens"]=np.full((n,8),29)
            cost[k,t,"ref"]=np.tile(np.arange(8),(n,1))
    stats={}
    for t in p.SYSTEMS+p.TAGS:
        for k in p.inp.modes(t):
            for name in ("cutoff","multiline","empty","prompt","new"):
                stats[t,k,name]=np.zeros(n,bool) if name in ("cutoff","multiline","empty") else np.full(n,20)
    x=dict(indices=b.indices,groups=b.groups,answers=answers,direct=direct,pairs=pairs,changed=changed,
        hits=np.where(b.same,2,1),scores=scores,stats=stats,cost=cost,
        passages=np.repeat("red fox yes",n),types=np.repeat("comparison",n),
        near=np.zeros(n,bool),extra=np.zeros(n,bool))
    def grade(indices,values,*,history):
        assert np.all(b.history[indices]==history)
        return p.grade.grade_strings(values,refs[indices])
    return b,x,grade


class Integrated(TestCase):
    def test_lock_and_primary(self):
        bank,all_rows,grade=sample()
        train,test=[p.take(all_rows,side) for side in (bank.history,~bank.history)]
        with patch.object(p.grade,"grades",side_effect=grade),patch.object(p,"LOCK",p.ROOT/"rank2/test_hotpot_trial.py"):
            hist=p.grades(train,True)["em"]
            report,actions=fit.fit(train,test,hist)
            self.assertEqual(json.loads(json.dumps(report,allow_nan=False)),report)
            grades=p.grades(test,False)
        final=trial.assess(report,(train,test,hist,actions),grades,draws=64,stability=64)
        obj=json.loads(json.dumps(final,allow_nan=False))
        self.assertEqual(final,obj)
        checked=alt.ch.replay(bank,report,final,grade)
        self.assertTrue(checked["action_digest_matched"])
        self.assertLess(max(checked["max_abs_error"].values()),1.e-12)
        self.assertEqual(report["costs"]["cr8"]["calls"],16)
        self.assertEqual(report["costs"]["oq8"]["calls"],16)
        self.assertEqual(report["costs"]["cr8"]["displays"],8)
        self.assertEqual(report["costs"]["oq8"]["displays"],8)

    def test_constant_law(self):
        groups=np.array([1,1,2,3,3,3])
        c=trial.Cluster(groups)
        constant=dict.fromkeys(d.SIGNS,np.full(6,1/3))
        s=c.primary(constant,64)
        self.assertAlmostEqual(s["I"]["se"],0)
        self.assertFalse(trial.decisions(s)[0]["passes"])

    def test_sequence(self):
        for i,stage in enumerate(d.STAGES):
            s={k:dict(p=.002) for k in d.SIGNS}
            s[stage[-1]]["p"]=.025
            decision=trial.decisions(s)
            self.assertEqual([v["passes"] for v in decision],[j<i for j in range(4)])
            self.assertEqual([v["tested"] for v in decision],[j<=i for j in range(4)])

    def test_shared_string(self):
        picks={k:np.array([[0,7,10]]) for v in d.SIGNS.values() for k in v}
        picks["cr8"]=np.array([[1,2,3]])
        a=d.bounds(picks,np.zeros((1,25),int))
        self.assertTrue(all(v==[0.,0.] for v in a.values()))
        b=d.bounds(picks,np.arange(25)[None,:])
        self.assertEqual(b["I"],[-1/3,1/3])

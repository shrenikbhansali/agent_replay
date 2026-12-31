"""Technical and numerical tests, no HELM archive access."""
import json,unittest
import numpy as np
from rank2 import helm_assess as ha,helm_panel as p,helm_fit as hf
from rank2.helm_independent import _analyze
from rank2.identity_aux import compare

def generate(rng,n,t,side):
    names=lambda i:side+str(i)
    groups=np.array([names(i-i%2) if i<6 else names(i) for i in range(n)])
    donors=np.array([names(i//4) for i in range(n)])
    answers={o:[[str(x) if x else '' for x in row] for row in rng.integers(0,10,(n,t))] for o in 'co'}
    for row in answers['c'][:5]:row[:]=['']*t
    passage={'e':['3 4 5 6']*n,'w':['7 8']*n}
    fits={k:rng.random(n)>.08 for k in p.SUITES}
    marks={}
    for o in 'co':
        y=(rng.random((n,t))<.45).astype(float)
        y[:,0]=y[:,2]
        marks[o]={m:y.copy() if m!='f1_score' else .85*y for m in p.h.METRICS}
    scores={k:{tag:rng.integers(0,5,(n,t)).astype(float)+marks[k[0]][p.METRIC]*(k[1]=='e')
                    for tag in ha.TAGS} for k in p.SUITES}
    return p.Side(np.arange(n),groups,donors,rng.random(n)<.8,answers,passage,scores,fits,marks)
class Pipeline(unittest.TestCase):
    def test_masks(self):
        def record(i,v):
            return dict(instance_id=str(i),train_trial_index=0,perturbation=None,
                        stats=[dict(name=dict(name=m),mean=v,count=1) for m in p.h.METRICS])
        raw=json.dumps([record(1,1),record(2,3.)])
        self.assertTrue((p.column(raw,['1','2'],['1'])==1).all())
        with self.assertRaises(AssertionError):p.column(raw,['1','2'],['2'])
        with self.assertRaises(AssertionError):p.column(raw,['1','2'],['1','2'])
        with self.assertRaises(AssertionError):p.column(json.dumps([record(1,1)]*2),['1'],['1'])

    def test_replay(self):
        rng=np.random.default_rng(8221)
        t=31
        a,b=generate(rng,32,t,'L'),generate(rng,45,t,'R')
        hidden=b.grades;b.grades=None
        lock=hf.forecast(a,b,{'test':'test'})
        self.assertIsNone(lock['assessment']['grades'])
        compare(json.loads(json.dumps(lock)),hf.forecast(a,b,lock['pins']))
        mutated=json.loads(json.dumps(lock))
        mutated['actions']['cq']['actions']['l1']='stale'
        with self.assertRaises(AssertionError):compare(mutated,lock)
        b.grades=hidden
        with self.assertRaises(AssertionError):hf.forecast(a,b,{})
        draws=87
        result=ha.run(a,b,lock,draws,draws)
        json.dumps(result,allow_nan=False)
        stats=result['metrics'][p.METRIC]
        ids=dict(select=np.repeat([True,False],[len(a.groups),len(b.groups)]),
                 groups=np.r_[a.groups,b.groups],wrong_groups=np.r_[a.donors,b.donors])
        y={k:np.vstack([a.y[k],b.y[k]]).astype(int) for k in 'co'}
        sc={k:{t:np.vstack([a.scores[k][t],b.scores[k][t]]) for t in ha.TAGS} for k in p.SUITES}
        other=_analyze(ids,y,sc,draws)
        names={'P_S-A':'rm_S-A','P_S-H':'rm_S-H','D_E-D_Q':'lm_interaction','D_E':'lm_D_E','D_E-D_W':'lm_D_E-W'}
        for key,name in names.items():compare(other['primary'][key],stats['primary'][name])
        for k,arm in other['cells'].items():
            for tag,columns in arm.items():
                if tag=='P':tag='rm_P'
                for l,v in columns.items():compare(v,stats['all'][k+'/'+tag+'/'+l])
        compare(other['donor_linked']['D_E-D_W'],stats['subsets']['linked']['estimates']['lm_D_E-W'])
        for k,v in stats['primary'].items():self.assertAlmostEqual(v['point'],result['refit']['effects'][k]['point'])
        self.assertEqual(sum(result['refit']['chosen'].values()),draws)

if __name__=='__main__':unittest.main()

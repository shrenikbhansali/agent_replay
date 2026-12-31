"""Check all aggregate decisions and the selection simulation before opening held-out data."""
import json,sys
from pathlib import Path
import numpy as np
from rank2.mt_data import ENROLL,PLAN,SEL,sha,ROOT,roster
from rank2.mt_select import RISK,SEED,DRAWS,code,VARIANTS
from rank2.mt_eval import choose

def verify(p=SEL):
    z=json.loads(p.read_text())
    assert (z['stage'],z['sealed'],z['seed'],z['draws'])==('select',True,SEED,DRAWS)
    assert z['code']==code() and z['enroll']==sha(ENROLL) and z['risk']==sha(RISK) and z['plan']==sha(PLAN)
    en=json.loads(ENROLL.read_text())['panels']
    refits=ROOT/'.bench/rank2'/z['job']/'refits.npz'
    assert z['refits']==sha(refits)
    ids={k for k in en if 'select' in en[k]}
    assert len(ids)==28 and len(z['variants'])==len(VARIANTS)-1
    with np.load(refits,allow_pickle=False) as bank:
        assert set(bank.files)==ids
        for variant in VARIANTS:
            group=z['panels'] if variant=='main' else z['variants'][variant]
            keep={k for k in ids if (variant not in ['first','second'] or 'esa-human' in k)
                  and (variant not in ('trim','organizers') or 'wmt25' in k)}
            assert set(group)==keep
            for k,x in group.items():
                meta=en[k]['select']
                assert x['variant']==variant and x['part']=='select'
                assert x['models']==roster(x['year'],variant)
                assert x['systems']==en[k]['systems'] and x['t']==len(x['systems']) and x['j']==len(x['models'])
                n=meta['n']
                if variant=='noblank':
                    assert n-en[k]['blank']<=x['n']<=n
                else:
                    if variant=='nospeech':n-=meta['domains'].get('speech',0)
                    assert n==x['n']
                if variant not in ('noblank','nospeech'):assert x['documents']==meta['components']
                assert x['costs']['calls']==x['t']*x['j']*x['n']
                assert len(x['threshold'])==x['j'] and min(x['threshold'])>=0
                assert x['rater']=={'first':1,'second':2}.get(variant,0)
                c=x['choices']
                assert len(c)==17+(variant=='main')
                for name,a in c.items():
                    v=np.array(a['score'])
                    assert len(v)==x['j'] and a['choice']==choose(v) and a['choice']==min(a['tied'])
                curve=np.array(x['curves'])
                assert curve.shape==(x['j'],x['t']) and np.ptp(curve[:,0])<1e-9
                for nm,idx in [('Full',-1),('Two',1),('Four',3),('Eight',7)]:
                    assert np.allclose(c[nm]['score'],curve[:,idx],atol=1e-10,rtol=0)
                if variant=='main':
                    M=bank[k];assert M.shape==(DRAWS,5) and 0<=M.min() and M.max()<x['j']
                    g=x['forecast']
                    assert 0<=g['weight']<=1
                    a,b=c['Full']['choice'],c['Pair']['choice']
                    assert g['gain']['Raw']>=-1e-12 and g['gain']['Margin']<=1e-10
                    assert np.isclose(g['gain']['Raw'],curve[a,-1]-curve[b,-1],atol=1e-10)
                    assert all(v==0. for v in g['gain'].values()) if a==b else True
                    for nm,i in [('pair',1),('full',0)]:
                        q=np.bincount(M[:,i],minlength=x['j'])/DRAWS
                        assert np.array_equal(q,g['accuracy'][nm+'_frequency'])
                    assert np.isclose(g['accuracy']['reselected_gain'],
                        (curve[M[:,0],-1]-curve[M[:,1],-1]).mean())
    return z
if __name__=='__main__':
    d=verify(Path(sys.argv[1]) if len(sys.argv)>1 else SEL)
    for unit in ['esa','mqm']:
        a=[x for x in d['panels'].values() if x['unit']==unit]
        assert len(a)==(23 if unit=='esa' else 5)
        print(unit,len(a),sum(x['n'] for x in a),d['covariance']['mde_'+unit])
    print('PASS',d['job'])

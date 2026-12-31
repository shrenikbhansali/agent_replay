"""Verify bootstrap structure, matched costs, deployment summaries and monotonic accounting."""
from pathlib import Path
import json,sys
import numpy as np
from rank2.cost_curve import ORDER,DENSE,CAPS,SUB,COMPARE,sha
from rank2.panel import ROOT,BASE
from rank2.decision import save

def check(task,path):
    data=json.loads(path.read_text())
    root=ROOT/'rank2/evidence/generators'
    true=json.loads((root/f'{task}_auc_gap.json').read_text())
    assert data['program']==sha(ROOT/'rank2/cost_curve.py')
    assert data['source']==json.loads((root/'dyadic.json').read_text())['panels'][task]['meta']['sha256']
    assert data['task']==task and data['models']==true['models']
    assert set(map(int,data['fixed']))==set(CAPS) and set(map(int,data['boot']))==set(SUB)
    for i,key in enumerate(['first','second']):
        a=true['roles'][key]['first']; f=data['folds'][i]
        assert a['n']==f['n'] and a['mixed']==f['mixed']
        np.testing.assert_allclose(np.array(a['accuracy'])[:,[0,-1]].T,[f['dense'],f['utility']],atol=1e-10,rtol=0)
        for b in CAPS:
            a=data['fixed'][str(b)]
            m=a['folds'][i]['methods']
            assert set(m)==set(ORDER)
            assert len({m[k]['spent'] for k in DENSE})==1
            assert len({m[k]['completed'] for k in DENSE})==1
            for mode,z in m.items():
                p=np.array(z['freq'])
                assert np.all(p>=0) and abs(p.sum()-1)<1e-12
                us=data['folds'][1-i]['utility']
                assert abs(z['utility']-p@us)<1.e-10 and abs(z['utility']+z['regret']-max(us))<1e-10
                assert abs(z['switch']-(1-p@p))<1e-10
                assert z['spent']<=b*len(p) and z['completed']<=f['mixed']
                if mode in DENSE:
                    assert z['spent']==min(f['cost'],b*len(p))
                    if z['spent']==f['cost'] and mode in ['auc','f32']:
                        v=np.array(f['dense' if mode=='auc' else 'utility'])
                        assert abs(p@v-v.max())<1.e-10
            for r,s in COMPARE:
                d=a['folds'][i]['diffs'][r+'-'+s]
                assert abs(d['gain']-m[r]['utility']+m[s]['utility'])<1e-10
                assert abs(d['gain'])<=d['grade_different']+1e-10<=d['chosen_different']+2e-10<=1.000000001
                v=a['contrasts'][r+'-'+s]
                assert abs(v['gain']-np.mean([q['diffs'][r+'-'+s]['gain'] for q in a['folds']]))<1e-10
                assert v['mcse']>=0
                if b in SUB:
                    boot=data['boot'][str(b)][r+'-'+s]
                    assert boot['ci99'][0]<=boot['ci95'][0]<=boot['ci95'][1]<=boot['ci99'][1]
    print(task,len(ORDER),data['boot_draws'],data['folds'])
    for b in map(str,SUB):
        for m in ['f32-auc','early-pair','halveearly-halvepair','early-early8']:
            x=data['fixed'][b]['contrasts'][m]
            print(b,m,*(round(100*k,4) for k in [x['gain'],*data['boot'][b][m]['ci95'],x['mcse']]))
    return data
if __name__=='__main__':
    for task,job in zip(['h7','h6'],sys.argv[1:]):
        filename=task+'_cost.json'
        dest=ROOT/'rank2/evidence/generators'/filename
        if job=='verify':check(task,dest)
        else:
            s=BASE/job
            z=check(task,s/filename)
            assert z['job']==job
            assert json.loads((s/f'{task}_cost_fixed.json').read_text())=={k:v for k,v in z.items() if not k.startswith('boot')}
            save(dest,z)

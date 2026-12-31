"""Reconcile fixed-cap cross-fit trials, freeze decisions and summarize all outcomes."""
import numpy as np
import json,sys
from rank2.label_cross import ROOT,sha,LOCK,ARMS,MODES,PCT,TRIALS,stamps
from rank2.label_lock import checked,read,bound,meanrows
from rank2.decision import save

def read_cross(job,part,prior):
    root=ROOT/'.bench/rank2'/job
    a=json.loads((root/'cross.json').read_text())
    assert a['part']==part and a['job']==job and all(a[k]==v for k,v in stamps().items())
    data={};banks={}
    for name,h in sorted(a['done'].items()):
        f=root/(name+'.json');q=root/(name+'.npz')
        assert sha(f)==h
        z=json.loads(f.read_text())
        k=z['key'];assert k.replace('/','_')==name and z['part']==part
        assert sha(q)==z['bank']
        assert all(z[x]==prior[k][x] for x in ('hash','n','t','j','raters'))
        assert list(map(int,z['runs']))==PCT
        banks[k]={}
        with np.load(q) as bank:
            assert len(bank.files)==len(ARMS)*len(MODES)*len(PCT)
            for pct,v in z['runs'].items():
                assert set(v)==set(ARMS)
                for arm,d in v.items():
                    assert 0<sum(d['used'])<=d['cap']==z['t']*(int(pct)*z['n']//100)
                    for mode in MODES:
                        name2='_'.join([pct,arm,mode])
                        t=bank[name2]
                        assert t.shape==(TRIALS,) and np.isfinite(t).all() and t.min()>=0
                        assert abs(t.mean()-d[mode]['error'])<1.e-12
                        assert sum(d[mode]['counts'])==TRIALS and len(d[mode]['counts'])==z['j']
                        banks[k][pct,arm,mode]=t
        data[k]=z
    assert set(data)==set(prior) and len(data)==23
    return data,banks

def counts(data):
    def panel(z):
        def actions(x):
            return dict(used=sum(x['used']),**{mode:x[mode]['counts'] for mode in MODES})
        return dict(hash=z['hash'],counts={pct:{nm:actions(x) for nm,x in d.items()} for pct,d in z['runs'].items()})
    return {k:panel(z) for k,z in data.items()}

def validate(path=LOCK):
    orig=checked()['panels']
    a=json.loads(path.read_text())
    assert a['stage']=='select' and a['sealed'] is True and all(a[k]==v for k,v in stamps().items())
    data,banks=read_cross(a['job'],'select',orig)
    assert counts(data)==a['panels']
    return a

def summary(data,banks):
    result={}
    for year in ('both','wmt24','wmt25'):
        kk=[k for k,d in data.items() if year=='both' or d['year']==year]
        result[year]={}
        for pct in map(str,PCT):
            r={}
            def errors(arm,mode):
                return np.mean([banks[k][pct,arm,mode] for k in kk],0)
            for arm in ARMS:
                u=[data[k]['runs'][pct][arm] for k in kk]
                b=dict(cap=sum(v['cap'] for v in u),slots=sum(sum(v['used']) for v in u),
                       grades=sum(sum(v['used'])*data[k]['raters'] for k,v in zip(kk,u)))
                for mode in MODES:
                    stat=meanrows([{k:v for k,v in d[mode].items() if k!='counts'} for d in u])
                    x=errors(arm,mode)
                    stat['mc']=bound(x)
                    for nm,h,g in [('simple','Weighted','center'),('weighted','Weighted','regression'),
                                   ('norm','Norm','regression'),('own',arm,'center')]:
                        stat[nm]=bound(x-errors(h,g))
                    b[mode]=stat
                r[arm]=b
            result[year][pct]=r
    return result

def main(job,part,other):
    prior=checked()['panels'] if part=='select' else read(other,part)[0]
    data,banks=read_cross(job,part,prior)
    z=dict(job=job,stage=part,**stamps())
    if part=='select':
        assert not LOCK.exists()
        save(LOCK,dict(**z,panels=counts(data),sealed=True))
        for a in data.values():
            for b in a['runs'].values():
                for d in b.values():
                    for mode in MODES:del d[mode]['counts']
    validate()
    sums=summary(data,banks)
    save(ROOT/'rank2/evidence'/('mt_cross_'+part+'.json'),dict(**z,panels=data,summary=sums))
    for arm,d in sums['both']['10'].items():
        print(arm,*[round(d[m]['error']*100,3) for m in MODES])
    print('PASS',part,job)

if __name__=='__main__':main(*sys.argv[1:])

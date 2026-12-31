"""Verify the grade-query experiment, summarize randomization and lock induced decisions."""
import sys,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from rank2.label_run import LOCK,ROOT,PLAN,SEL,sha,PCT,ARMS,TRIALS,stamps
from rank2.mt_data import ENROLL
from rank2.mt_lock import verify
from rank2.decision import save
from rank2.incoming import LOCK as INCOMING, PLAN as INCOMING_PLAN, B
from rank2.mt_admission import IDS,check_admission
from rank2 import incoming

def check_incoming():
    z=json.loads(INCOMING.read_text())
    a=check_admission()
    assert z['code']==sha(Path(incoming.__file__)) and z['plan']==sha(INCOMING_PLAN)
    assert z['selection']==sha(SEL) and z['ids']==sha(IDS)
    assert set(z['panels'])==set(a['panels'])
    for k,r in z['panels'].items():
        assert set(r)==set(a['panels'][k]['omit'])
        for s,v in r.items():
            o=a['panels'][k]['omit'][s]
            assert all(v['choice'][act]==d for act,d in o['choice'].items())
            assert len(v['mixed'])==8 and abs(sum(v['mixed'])-1)<1.e-9 and min(v['mixed'])>=-1.e-9
            assert all(0<=i<8 for i in v['choice'].values())
            assert v['mixed_hi']+1.e-8>=v['mixed_lo']>=v['mixed_hi']-1.e-7
            assert v['mixed_hi']<=min(v['robust_regret'])+1.e-7
    path=ROOT/'.bench/rank2'/z['job']/'bho.npy'
    assert sha(path)==z['bho']['bank']
    b=np.load(path)
    assert b.shape==(B,5)
    for i,rule in enumerate(z['bho']['rules']):
        np.testing.assert_array_equal(np.bincount(b[:,i],minlength=8)/len(b),z['bho']['freq'][rule])
    return z

def read(job,part):
    base=verify()['panels']
    en=json.loads(ENROLL.read_text())['panels']
    f=ROOT/'.bench/rank2'/job
    a=json.loads((f/'labels.json').read_text())
    assert (a['part'],a['job'])==(part,job)
    assert all(a[k]==v for k,v in stamps().items())
    assert len(a['completed'])==23
    out={};draws={}
    for stem,h in sorted(a['completed'].items()):
        p=f/(stem+'.json')
        assert sha(p)==h
        d=json.loads(p.read_text())
        key=d['key'];v=base[key]
        assert key.replace('/','_')==stem and v['unit']=='esa' and part==d['part']
        assert d['n']==en[key][part]['n']
        for k in ('year','lp','j','t','raters'):assert d[k]==v[k]
        if part=='select':
            assert v['fingerprint']==d['hash']
            u=d['equal']
            assert u['cap']==v['costs']['support'] and u['exact']==v['choices']['Full']['choice']
            assert max(u['sparse'],u['whole'])<=u['cap'] and u['cap']-u['whole']<d['t']
            assert all(sum(vals)==TRIALS for vals in u['counts'].values())
        else:assert d['equal'] is None
        assert list(map(int,d['runs']))==PCT
        file=f/(stem+'.npz')
        assert sha(file)==d['bank']
        draws[key]={}
        with np.load(file) as trials:
            assert len(trials.files)==2*len(PCT)*len(ARMS)
            for pct,r in d['runs'].items():
                assert set(r)==set(ARMS)
                cap=d['t']*(d['n']*int(pct)//100)
                for name,vv in r.items():
                    assert vv['min']<=vv['mean']<=vv['max']<=vv['cap']==cap
                    if name!='Bernoulli':
                        assert vv['min']==vv['max']
                        assert vv['bands']['coverage']==vv['bands']['both']
                        assert vv['bands']['meanBoth']<=vv['bands']['meanCompletion']+1.e-10
                    if name in ['Variance','Range']:
                        assert vv['solver']['lower']<=vv['solver']['upper']+1.e-10
                    for mode,suffix in [('center',''),('proxy','Proxy')]:
                        x=trials[pct+'_'+name+suffix]
                        assert x.shape==(TRIALS,) and np.isfinite(x).all() and np.min(x)>=0
                        assert abs(x.mean()-vv[mode]['error'])<1.e-12
                        assert len(vv[mode]['counts'])==d['j'] and sum(vv[mode]['counts'])==TRIALS
                        draws[key][pct,name,mode]=x
        out[key]=d
    assert set(out)=={k for k in base if base[k]['unit']=='esa'}
    return out,draws

def bound(v):
    a=v.mean();r=1.96*v.std(ddof=1)/np.sqrt(len(v))
    return [float(x) for x in (a,a-r,a+r)]

def meanrows(rows):
    assert rows and all(set(d)==set(rows[0]) for d in rows)
    return {k:float(np.mean([v[k] for v in rows])) for k in rows[0]}

def summary(data,draws):
    result={}
    for year in ['both','wmt24','wmt25']:
        keys=[k for k,v in data.items() if year=='both' or v['year']==year]
        summary={}
        for pct in map(str,PCT):
            r={};arr={}
            for name in ARMS:
                a=[data[k]['runs'][pct][name] for k in keys]
                b=dict(cap=sum(v['cap'] for v in a),slots=sum(v['mean'] for v in a),
                    grades=sum(v['mean']*data[k]['raters'] for k,v in zip(keys,a)))
                if name!='Bernoulli':
                    b['bands']=meanrows([v['bands'] for v in a])
                    b['failures']=int(sum(v['bands']['empty'] for v in a))
                else:b['overflow']=sum(v['solver']['overflow'] for v in a)
                if name in ('Variance','Range'):
                    b['gap']=max(v['solver']['gap'] for v in a)
                    b['solver']=meanrows([v['solver'] for v in a])
                for mode in ('center','proxy'):
                    stats=meanrows([{k:x for k,x in v[mode].items() if k!='counts'} for v in a])
                    trial=np.mean([draws[k][pct,name,mode] for k in keys],axis=0)
                    arr[name,mode]=trial
                    stats['mc']=bound(trial)
                    assert abs(stats['error']-stats['mc'][0])<1.e-12
                    b[mode]=stats
                r[name]=b
            for (name,mode),x in arr.items():
                for cmp in ['Segment','Norm','Envelope']:
                    r[name][mode]['minus'+cmp]=bound(x-arr[cmp,mode])
            summary[pct]=r
        result[year]=summary
    return result

def actions(d):
    freq={p:{m:{mode:x[mode]['counts'] for mode in ['center','proxy']} for m,x in v.items()}
          for p,v in d['runs'].items()}
    return dict(n=d['n'],t=d['t'],j=d['j'],raters=d['raters'],hash=d['hash'],equal=d['equal'],
        counts=freq,reads={p:{m:x['mean'] for m,x in v.items()} for p,v in d['runs'].items()})

def checked(path=LOCK):
    check_incoming()
    a=json.loads(path.read_text())
    assert all(a[k]==v for k,v in stamps().items())
    assert a['stage']=='select' and a['sealed'] is True
    data,draws=read(a['job'],'select')
    assert {k:actions(d) for k,d in data.items()}==a['panels']
    return a

def main(job,part):
    data,draws=read(job,part)
    sums=summary(data,draws)
    a=dict(job=job,stage=part,**stamps())
    if part=='select':
        assert not LOCK.exists()
        save(LOCK,dict(**a,sealed=True,panels={k:actions(v) for k,v in data.items()}))
        checked()
    else:checked()
    # Exclude redundant frequencies on selection. Keep all per-panel effects and optimization gaps.
    if part=='select':
        for z in data.values():
            del z['equal']
            for r in z['runs'].values():
                for v in r.values():
                    for mode in ('center','proxy'):del v[mode]['counts']
    dest=ROOT/'rank2/evidence'/('mt_labels_'+part+'.json')
    save(dest,dict(**a,panels=data,summary=sums))
    for k,r in sums['both']['10'].items():
        print(k,*[round(100*r[m]['error'],3) for m in ('center','proxy')],
              'coverage',r.get('bands',{}).get('coverage'),'gap',r.get('gap'))
    print('PASS',job,part,len(data))

if __name__=='__main__':main(*sys.argv[1:])

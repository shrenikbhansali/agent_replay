"""Assess the frozen survey-induced T selections on independent WMT documents."""
from rank2.mt_verify import check
from rank2.mt_lock import verify
from rank2.label_run import LOCK as LABEL,TRIALS
from rank2.label_cross import LOCK as CROSS,MODES
from rank2.cross_lock import validate
from rank2.mt_data import sha,ROOT,SEL,samples
from rank2.mt_eval import top,group_weights
from rank2.mt_inference import Resampling,SEED,DRAWS,interval
from rank2.decision import save
import json,os
import numpy as np
from pathlib import Path
from collections import defaultdict

def designs(a,b,c):
    # (resource cap, actual usage, judge distribution)
    result={}
    n,t,j=c['n'],c['t'],c['j']
    assert a['hash']==b['hash']==c['fingerprint']
    def add(name,cap,usage,counts):
        probs=np.asarray(counts,dtype=float)/TRIALS
        assert probs.shape==(j,) and np.all(probs>=0.) and abs(probs.sum()-1)<1.e-10
        assert 0<usage<=cap<=n*t
        result[name]=(cap,usage,probs)
    basis=np.eye(j)*TRIALS
    for name,v in c['choices'].items():
        if name in ['Full','Pair','Two','Eight','RRP']:add(name,n*t,n*t,basis[v['choice']])
    u=a['equal']
    add('Support',u['cap'],u['cap'],basis[u['exact']])
    for name,h in u['counts'].items():
        add(name,u['cap'],u['sparse' if name=='SparsePair' else 'whole'],h)
    for key,which in [(a,'survey'),(b,'fold')]:
        for pct,arms in key['counts'].items():
            cap=t*(n*int(pct)//100)
            for arm,v in arms.items():
                size=a['reads'][pct][arm] if which=='survey' else v['used']
                for mode in (['center','proxy'] if which=='survey' else MODES):
                    add('/'.join([which,pct,arm,mode]),cap,size,v[mode])
    return result

def rows(survey,cross,base,d,w,judged,report,view):
    plans=designs(survey,cross,base)
    keys=list(plans)
    p=np.stack([z[-1] for z in plans.values()])
    raw=view.reduce(judged)
    expect=p@raw.value
    assert np.max(abs(np.array(report['curves'])[:,-1]-raw.value))<1.e-10
    assert abs(raw.value.max()-report['scores']['FieldOracle']['value'])<1.e-10
    assert abs(expect[keys.index('Full')]-expect[keys.index('Support')])<1.e-10
    assert abs(expect[keys.index('Pair')]-report['scores']['Pair']['value'])<1.e-10
    f,b=[report['actions'][v] for v in ('Full','Pair')]
    vhat=(p@np.square(raw.value)-np.square(expect)).clip(min=0.)/(TRIALS-1)
    panel={}
    for i,name in enumerate(keys):
        cap,use,pr=plans[name]
        panel[name]=dict(cap=cap,slots=use,values=base['raters']*use,
            utility=float(expect[i]),regret=float(raw.value.max()-expect[i]),mcvariance=float(vhat[i]),
            agree_full=float(pr[f]),agree_pair=float(pr[b]),selection_regret=float(base['choices']['Full']['score'][f]
                -pr@np.array(base['choices']['Full']['score'])))
    return panel,raw.draw@p.T

def summarize(data,draws):
    keys=list(data[0])
    assert all(list(z)==keys for z in data)
    r={}
    N=len(data)
    a=draws/N
    bounds=interval(a)
    intervals={u:interval(a-a[:,keys.index(u),None]) for u in ('Full','Pair')}
    for i,key in enumerate(keys):
        x={}
        for name in data[0][key]:
            val=sum(z[key][name] for z in data)
            if name=='mcvariance':
                x['mcse']=float(np.sqrt(val)/N)
            else:x[name]=val if name in ['values','slots','cap'] else val/N
        x['ci']=[v[i] for v in bounds]
        for u in intervals:
            x['minus'+u]=x['utility']-sum(z[u]['utility'] for z in data)/N
            x['ci'+u]=[v[i] for v in intervals[u]]
        r[key]=x
    return r

def main():
    control=check()['analyses']['main'];original=verify()
    cross=validate();record=json.loads(LABEL.read_text())
    data={d.key:d for d in samples('assess')};rng=Resampling(data)
    panels={};results={};banks={}
    for k in sorted(cross['panels']):
        d=data[k];z=control['panels'][k];base=original['panels'][k]
        assert z['fingerprint']==d.fingerprint()
        w=group_weights(d.groups);view=rng.view(d,w)
        judges=(top(d.scores)*d.grade()[:,:,None]).sum(1)
        table,x=rows(record['panels'][k],cross['panels'][k],base,d,w,judges,z,view)
        panels[k]=table
        for name in ('both',d.year):
            if name not in banks:banks[name]=np.zeros_like(x)
            banks[name]+=x
    assert len(panels)==23 and len(next(iter(panels.values())))==209
    for name,B in banks.items():
        sub=[z for k,z in panels.items() if name=='both' or k.startswith(name)]
        t=results[name]=summarize(sub,B)
        for m in ('Pair','Full'):
            stored=control['summary'][name+'-esa']['scores'][m]
            assert np.allclose(t[m]['ci'],stored['ci'],rtol=0,atol=1.e-9)
            assert abs(t[m]['utility']-stored['value'])<1.e-9
        print(name,len(sub),t['Support']['utility'],t['Support']['slots'],t['WholeFull']['utility'])
    out=dict(job=os.environ['SLURM_JOB_ID'],code=sha(Path(__file__)),locked=[sha(q) for q in (SEL,LABEL,CROSS)],
        seed=SEED,draws=DRAWS,trials=TRIALS,panels=panels,summary=results)
    save(Path(os.environ['RANK_PRIVATE'])/'budget.json',out)
    print('PASS',len(panels),len(t))
if __name__=='__main__':main()

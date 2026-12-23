"""Compare assisted/independent imitation and mixtures on the same successful histories."""
import sqlite3,sys
from pathlib import Path
import numpy as np
import student1186 as b
import report1185 as d
from intervals1168 import Paired
from bxproof import ROOT,sha,load,read,freeze,confirm,tasks

SCORES=('win','fast','cost','illegal')
VIEWS=('none','cue')
def fetch(tags,edited=False):
    from switch1189 import OUT as exchange
    units=[];runs={};index={};initial={};order={};labels={}
    workers=[('successor1168',b.u.OUT),('student1186',b.OUT)]
    if edited:workers.append(('switch1189',exchange))
    for worker,store in workers:
        for task in tasks(tags,worker):
            job=task['job'];node=store/job
            assert job not in runs
            info,run=confirm(store,task)
            args=list(task['args'])
            switch=args.pop()if worker=='switch1189'else'original'
            assert args==info['args']
            m,seed,start,donor,view,arm,subset,mode,rate=args
            if start!='fresh':continue
            assert m==run['model'] and int(seed)==run['seed']
            state=info['state']['before'],run['device']
            assert state==initial.setdefault((m,seed),state)
            ds=info['training'];pre=ds.get('old',ds)
            order_key=(seed,donor,view,arm if subset=='all'else'shared')
            assert ds['order']==pre['order']==order.setdefault(order_key,pre['order'])
            assert pre['labels']==labels.setdefault((seed,donor,view,arm,subset),pre['labels'])
            assert ds['games']==ds['stats']['steps'] and ds['stats']['n']==ds['games']*8
            assert set(info['metrics'])==set(VIEWS)
            y=[]
            for setting in VIEWS:
                rows=read(node/(setting+'.jsonl'))
                assert info['metrics'][setting]==b.s.metrics(rows)
                ids=[(r['key'],r['family'],r['room'])for r in rows]
                if not units:units=ids
                assert ids==units and len(set(ids))==len(ids)==212
                y.append([[int(r['win']),int(r['win']and len(r['steps'])<=10),
                          len(r['steps'])if r['win']else 50,sum(not a['legal']for a in r['steps'])]for r in rows])
            key=(m,donor,view,subset,rate,arm,mode,switch)
            assert seed not in index.setdefault(key,{})
            index[key][seed]=job
            runs[job]=dict(run,before=state[0],outcomes=np.asarray(y).transpose(1,0,2).tolist())
    assert units and runs
    groups=[r[2]for r in units]
    public=[[f,sorted(set(groups)).index(room)]for _,f,room in units]
    return groups,public,runs,index
def arr(runs,ids,seeds):
    return np.asarray([runs[ids[seed]]['outcomes']for seed in seeds],dtype=float)
def window(diffs):
    """p in [0,1] for which each linear function (1-p)*a+p*b is strictly positive."""
    lo,hi=0.,1.
    for a,b in diffs:
        if max(a,b)<=0:return None
        if b>a:lo=max(lo,float(-a/(b-a)))
        if b<a:hi=min(hi,float(a/(a-b)))
    if hi<=lo:return None
    return [lo,hi]
def estimates(groups,runs,index):
    results={};cache={};grid={}
    for key,ids in index.items():
        *prefix,arm,mode,change=key
        assert change=='original'
        grid[tuple(prefix)+('fresh',arm,mode)]={s:{v:np.array(runs[j]['outcomes'])[:,i,:]
                            for i,v in enumerate(VIEWS)}for s,j in ids.items()}
        if mode in VIEWS:continue
        opts=['none','cue']+(['episodes']if mode=='mix'else[])
        refs={t:index.get(tuple(prefix)+(arm,t,change),{})for t in opts}
        seeds=sorted(set(ids)&set(refs['none'])&set(refs['cue']))
        if not seeds:continue
        if len(seeds)not in cache:cache[len(seeds)]=Paired(groups,len(seeds),1186)
        ci=cache[len(seeds)]
        a=arr(runs,ids,seeds)
        row=dict(seeds=seeds,groups=ci.groups,means=a.mean((0,1)).tolist(),
                 wins=a[:,:,:,0].sum(axis=1).tolist(),comparisons={})
        diffs=[]
        for target,fit in refs.items():
            common=sorted(set(seeds)&set(fit))
            if not common:continue
            x=arr(runs,ids,common);y=arr(runs,fit,common)
            pair=ci if common==seeds else Paired(groups,len(common),1186)
            contrasts={col:pair.display(x[:,:,0,j],x[:,:,1,j],y[:,:,0,j],y[:,:,1,j],100 if j<2 else 1)
                       for j,col in enumerate(SCORES)}
            row['comparisons'][target]=dict(seeds=common,**contrasts)
            if target in VIEWS:
                diffs.append((x-y)[:,:,:,0].mean((0,1)))
        row.update(worst=100*float(a[:,:,:,0].mean((0,1)).min()),better_than_both=window(diffs))
        label='/'.join(prefix+[arm,mode])
        results[label]=row
        print(label,seeds,'vs specialists',*[round(row['comparisons'][k]['win']['equal']['mean'],2)
                                     for k in VIEWS],row['better_than_both'],flush=True)
    interact={}
    for k in grid:
        if k[-2:]!=('A','cue'):continue
        if all(k[:-2]+(log,v)in grid for log in ['I','A']for v in VIEWS):
            interact=d.analyze(groups,grid);break
    assert results or interact
    return results,interact
def run(name,tags):
    assert window([(-1,1),(3,-1)])==[.5,.75] and window([(-1,-1)])is None
    assert window([(0,1),(1,0)])==[0.,1.] and window([(0,0)])is None
    groups,units,runs,index=fetch(tags)
    compare,interact=estimates(groups,runs,index)
    sources={f.name:sha(f)for f in (Path(__file__),Path(d.__file__),b.PLAN,Path(b.__file__),
                                    ROOT/'src/bxproof.py',ROOT/'src/intervals1168.py')}
    freeze(b.OUT/(name+'.json'),dict(units=units,sources=sources,runs=runs,practice=compare,interactions=interact))
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])

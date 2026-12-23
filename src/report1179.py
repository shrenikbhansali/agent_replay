"""Comparable effects for scale and text-only observations, with paired task arrays."""
import sqlite3,sys
from pathlib import Path
import numpy as np
import scale1179 as s
import nomenu1184 as n
from intervals1168 import Paired
from report1175 import scores,COLUMNS
from bxproof import ROOT,sha,read,confirm,tasks,freeze
def collect(study,tags):
    worker={s:'scale1179',n:'nomenu1184'}[study]
    grids={};runs={};units={};initial={};labels={};devices={};pins={}
    for task in tasks(tags,worker):
        job=task['job']
        info,rec=confirm(study.OUT,task)
        m,seed=task['args'][:2]
        assert rec['model']==m and rec['seed']==int(seed)
        assert info['args']==task['args']and info['device']==devices.setdefault(m,info['device'])
        if m not in pins:
            pins[m]=study.pins(m)
            if m=='qwen3':pins[m].update(qwen_panel=sha(ROOT/'src/qwen_panel.py'),thinking=False)
        assert info['pins']==pins[m]
        state=info['state'];measures={}
        if study==s:
            assert set(state)==set(s.ARMS)|{'initial'}and len(set(state.values()))==4
            init=state['initial'];arms=s.ARMS
        else:
            init=state['before'];arms=[task['args'][2]]
        assert init==initial.setdefault((m,seed),init)
        for a in arms:
            ds=info['training'][a]if study==s else info['training']
            if a=='base':
                assert ds is None and state['before']==state['after']
                continue
            assert ds['labels']==labels.setdefault(seed,ds['labels'])
            assert ds['stats']['steps']==222 and ds['stats']['n']==1776
            assert ds['shown']=={'mix':888,'always':1776,'never':0}[a]
        for key,metrics in info['metrics'].items():
            if study==s:arm,split,view=key.split('_')
            else:arm=arms[0];split,view=key.split('_')
            rr=read(study.OUT/job/(key+'.jsonl'))
            assert study.s.metrics(rr)==metrics and len(rr)==120
            ids=[(x['key'],x['family'],x['room'],x['steps'][0]['before'])for x in rr]
            assert ids==units.setdefault(split,ids)and len(set(v[0]for v in ids))==len(rr)
            data=[scores(row)for row in rr]
            group=grids.setdefault((m,split,arm,view),{})
            assert seed not in group
            group[seed]=np.asarray(data);measures[key]=data
        runs[job]=dict(rec,state=state,outcomes=measures)
    assert runs
    return grids,runs,units
def analyze(study,tags):
    groups,runs,units=collect(study,tags)
    comparisons={};samples={}
    for m,split in sorted({k[:2]for k in groups}):
        rooms=[x[2]for x in units[split]]
        for a,b in [('never','always'),('mix','never'),('mix','always'),('never','base'),('always','base'),('mix','base')]:
            grid=[groups.get((m,split,arm,v),{})for arm in (a,b)for v in ('none','cue')]
            seeds=sorted(set.intersection(*(set(g)for g in grid)))
            if not seeds:continue
            key=(split,len(seeds))
            if key not in samples:samples[key]=Paired(rooms,len(seeds),1179 if study==s else 1184)
            ci=samples[key];arrs=[np.stack([g[k]for k in seeds])for g in grid]
            results={col:ci.display(*(x[:,:,j]for x in arrs),scale=scale)
                     for j,(col,scale)in enumerate(COLUMNS.items())}
            name='/'.join((m,split,a,b))
            comparisons[name]=dict(seeds=seeds,groups=ci.groups,**results)
            print(name,seeds,[round(results['win'][v]['mean'],2)for v in ('none','cue','interaction')])
    assert comparisons
    public={split:[[fam,sorted({x[2]for x in ids}).index(r)]for _,fam,r,_ in ids]for split,ids in units.items()}
    sources={f.name:sha(f)for f in (Path(__file__),study.PLAN,Path(study.__file__),ROOT/'src/bxproof.py',
                                    ROOT/'src/intervals1168.py',ROOT/'src/report1175.py')}
    return dict(sources=sources,columns=list(COLUMNS),units=public,runs=runs,comparisons=comparisons)
if __name__=='__main__':
    which,name,*tags=sys.argv[1:]
    study={'scale':s,'text':n}[which]
    freeze(study.OUT/(name+'.json'),analyze(study,tags))

"""Paired room and fit analysis for the controlled visibility experiments."""
import sys,sqlite3
from pathlib import Path
import numpy as np
import credit1175 as study
from intervals1168 import Paired
from bxproof import ROOT,freeze,confirm,tasks,sha,read
COLUMNS=dict(win=100,fast=100,cost=1,invalid=1,any_invalid=100,prompt=1,output=1)
def scores(row):
    steps=row['steps'];win=int(row['win']);n=len(steps)
    assert 1<=n<=50 and (win or n==50)
    invalid=sum(not s['legal']for s in steps)
    return [win,win*int(n<=10),n if win else 50,invalid,int(invalid>0),
            sum(s['tokens']for s in steps),sum(len(s['ids'])for s in steps)]
def label(teacher,helper,rule):
    return rule if teacher==helper=='memory'else '.'.join([teacher,helper,rule])
def margins(low,high,variant):
    assert low['inputs']!=high['inputs']
    keys=['labels','text','contexts','shown','stats']
    if variant=='content':
        keys+=['masks']
        assert high['matched']-low['matched']==124 and high['shown']==1776
    if variant=='slotverb':
        keys+=['slotverb']
        assert (low['matched'],high['matched'])==(296,411)
    if variant=='exact':
        keys+=['commands']
        assert (low['matched'],high['matched'])==(309,379)
    for key in keys:assert low[key]==high[key],(key,low[key],high[key])
    return dict(equal=keys,low=low['matched'],high=high['matched'],displayed=low['shown'],
                search_low=low['search'],search_high=high['search'])
def collect(tags):
    runs={};idx={};panels={};init={};labels={};devices={};pins={}
    for task in tasks(tags,'credit1175'):
        info,rec=confirm(study.OUT,task)
        m,seed,teacher,helper,rule,block=task['args']
        arm=label(teacher,helper,rule);job=task['job'];fit=info['training']
        if m not in pins:
            pins[m]=study.pins(m)
            if m=='qwen3':pins[m].update(qwen_panel=sha(ROOT/'src/qwen_panel.py'),thinking=False)
        assert info['args']==task['args']and info['pins']==pins[m]
        assert m==rec['model']and int(seed)==rec['seed']and job not in runs
        assert rec['device']==devices.setdefault(m,rec['device'])
        assert info['state']['before']==init.setdefault((m,seed),info['state']['before'])
        assert fit['labels']==labels.setdefault((teacher,seed),fit['labels'])
        assert fit['stats']['n']==1776 and fit['stats']['steps']==222
        measures={}
        for name,metrics in info['metrics'].items():
            split,view=name.split('_')
            assert block in ('both',split)
            rr=read(study.OUT/job/(name+'.jsonl'))
            assert study.s.metrics(rr)==metrics and len(rr)==120
            ids=[(r['key'],r['family'],r['room'],r['steps'][0]['before'])for r in rr]
            assert len(set(x[0]for x in ids))==120
            assert ids==panels.setdefault(split,ids)
            measures[name]=[scores(r)for r in rr]
            matches=idx.setdefault((m,arm,split,view),{})
            assert seed not in matches
            matches[seed]=job
        runs[job]={**rec,'arm':arm,'state':info['state'],'outcomes':measures}
    assert runs
    return runs,idx,panels
def compare(tags):
    runs,idx,panels=collect(tags)
    tests=[(x+'_low',x+'_high',x)for x in ['slotverb','exact','plain']]
    tests+=[('memory.exchange.always','always','content')]
    tests+=[(a,b,None)for a,b in [('never','always'),('hide','show'),('late','early'),
             ('search','navigate'),('mix','show'),('search','early'),('hide','search')]]
    tests+=[(a,b,None)for a in ['slotverb_low','slotverb_high','mix','hide','search','navigate','early','late']
                   for b in ['mix','never','always']if a!=b]
    for other in ('human','hash'):
        tests+=[(label(other,'memory','never'),label(other,'memory','always'),None),
                ('never',label('memory',other,'always'),None),
                ('always',label('memory',other,'always'),None)]
    cache={};out={};units={};checks={}
    for split,ids in panels.items():
        groups=[v[2]for v in ids];rooms=sorted(set(groups))
        units[split]=[[f,rooms.index(g)]for _,f,g,_ in ids]
        for m in sorted({key[0]for key in idx}):
            for a,b,kind in tests:
                grid=[idx.get((m,arm,split,view),{})for arm in (a,b)for view in ('none','cue')]
                seeds=sorted(set.intersection(*(set(v)for v in grid)))
                if not seeds:continue
                stamp='/'.join((m,split,a,b))
                if kind:
                    checks[stamp]={k:margins(runs[grid[0][k]]['inputs'],runs[grid[2][k]]['inputs'],kind)for k in seeds}
                for k in seeds:
                    for i in (0,2):assert runs[grid[i][k]]['state']==runs[grid[i+1][k]]['state']
                key=(split,len(seeds))
                if key not in cache:cache[key]=Paired(groups,len(seeds),1175)
                ci=cache[key]
                arrays=[np.asarray([runs[cell[k]]['outcomes'][split+'_'+view]for k in seeds])
                        for cell,view in zip(grid,('none','cue')*2,strict=True)]
                estimates={metric:ci.display(*(z[:,:,j]for z in arrays),scale=scale)
                           for j,(metric,scale)in enumerate(COLUMNS.items())}
                out[stamp]=dict(seeds=seeds,groups=ci.groups,**estimates)
                print(stamp,seeds,{k:round(v['mean'],2)for k,v in estimates['win'].items()
                                     if k in ('none','cue','interaction')},flush=True)
    sources={p.name:sha(p)for p in [Path(__file__),study.PLAN,ROOT/'src/bxproof.py',ROOT/'src/intervals1168.py']}
    return dict(sources=sources,columns=list(COLUMNS),runs=runs,units=units,checks=checks,comparisons=out)
if __name__=='__main__':
    name,*tags=sys.argv[1:];report=compare(tags)
    assert report['comparisons']
    freeze(study.OUT/(name+'.json'),report)

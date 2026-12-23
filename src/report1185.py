"""Contrast acquisition history and visibility on paired tasks, recipients, and fit seeds."""
import sqlite3,sys
from pathlib import Path
import numpy as np
import report1168 as early
from intervals1168 import Paired
from bxproof import ROOT,sha,freeze,load
import logbank1185 as logs
# Cell order I−, A−, I+, A+.
TERMS={'withhold_I':[1,0,-1,0],'withhold_A':[0,1,0,-1],
       'withhold_average':[.5,.5,-.5,-.5],'I_minus_A_hidden':[1,-1,0,0],
       'I_minus_A_visible':[0,0,1,-1],'D':[-1,1,1,-1]}
def contrasts(cells):
    return {key:np.tensordot(np.asarray(w),cells,axes=(0,0))for key,w in TERMS.items()}
def estimate(cells,groups,seeds):
    n=len(seeds);assert cells.shape==(4,n,len(groups),2,4)
    ci=Paired(groups,n,1185)
    out={}
    for term,diffs in contrasts(cells).items():
        out[term]={}
        for j,col in enumerate(('win','fast','cost','invalid')):
            alone,helped=diffs[:,:,0,j],diffs[:,:,1,j]
            out[term][col]={v:ci.effect(d,scale=100 if j<2 else 1)
                         for v,d in [('none',alone),('cue',helped),('interaction',alone-helped)]}
    return dict(seeds=seeds,groups=ci.groups,contrasts=out,means=cells.mean(axis=(1,2)).tolist(),
                wins_by_fit=cells[:,:,:,:,0].sum(axis=2).tolist())
def analyze(groups,grid):
    arms=[('I','none'),('A','none'),('I','cue'),('A','cue')]
    cache={};report={}
    for recipient,donor,view,subset,rate in sorted({k[:5]for k in grid}):
        if rate!='0.0001':continue
        key=(recipient,donor,view,subset,rate)
        fit=[grid.get(key+('fresh',a,hint),{})for a,hint in arms]
        seeds=sorted(set.intersection(*(set(d)for d in fit)))
        if not seeds:continue
        prefix='/'.join([donor,view,subset,recipient])
        for name,candidates in [('first',['116801']),('additional',['116802','116803']),
                                ('all',['116801','116802','116803'])]:
            if not set(candidates)<=set(seeds):continue
            arr=np.asarray([[[d[seed][k]for k in ('none','cue')]for seed in candidates]for d in fit])
            arr=np.swapaxes(arr,2,3)
            assert arr.shape==(4,len(candidates),len(groups),2,4)
            cache.setdefault((donor,view,subset,name),{})[recipient]=arr
            report[prefix+'/'+name]=estimate(arr,groups,candidates)
    for (donor,view,subset,name),arrs in cache.items():
        if set(arrs)!={'o37','phi14','qwen3'}:continue
        pooled=np.mean(list(arrs.values()),axis=0)
        tag='/'.join([donor,view,subset,'equal_families',name])
        report[tag]=estimate(pooled,groups,report['/'.join([donor,view,subset,'qwen3',name])]['seeds'])
    assert report
    return report
def test():
    z=np.asarray([184,192,120,56])
    d=contrasts(z)
    assert d['withhold_average']==100 and d['D']==72 and d['I_minus_A_visible']==64
    assert d['withhold_A']-d['withhold_I']==d['I_minus_A_visible']-d['I_minus_A_hidden']
    assert contrasts(np.asarray([2,2,0,0]))['D']==0
def run(name,tags):
    test()
    units,runs,grid=early.collect(tags)
    groups=[x[2]for x in units['new']]
    panel=analyze(groups,grid)
    for label,v in panel.items():
        d=v['contrasts']['D']['win']
        print(label,*[[round(x,2)for x in [d[k]['mean'],*d[k]['interval']]]for k in ('none','cue','interaction')],flush=True)
    sources={p.name:sha(p)for p in [Path(__file__),logs.PLAN,Path(early.__file__),ROOT/'src/bxproof.py',
                                    ROOT/'src/intervals1168.py',ROOT/'src/successor1168.py']}
    resolved={k:dict(check=r['check'],args=r['args'],outcomes=r['outcomes'])for k,r in runs.items()if r['args'][2]=='fresh'}
    frame=[[f,sorted(set(groups)).index(room)]for _,f,room in units['new']]
    freeze(logs.OUT/(name+'.json'),dict(sources=sources,runs=resolved,units=frame,estimates=panel,terms=TERMS))
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])

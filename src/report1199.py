"""Recover the two directional effects for one frozen collector under both collection policies."""
import sqlite3,sys,os
from pathlib import Path
import numpy as np
import action1199 as a
from action1199 import f,OUT,ROOT,INDEX,load,sha,hx
import report1198 as r
from report1189 import contrasts
from bxproof import tasks,confirm,freeze
from intervals1168 import Paired
NAMES={'before':'solo_minus_helped','after':'edited_solo_minus_helped','gain_A':'gain_helped',
       'loss_I':'loss_solo','B':'B','remaining':'remaining'}
def pins(env,m,d):
    base=a.pins(env,m,d)
    if env=='alf'and m=='qwen3':base=dict(base,qwen_panel=sha(ROOT/'src/qwen_panel.py'),thinking=False)
    return base
def collect(tags):
    originals,panels,grid=r.fetch(tags)
    byargs={tuple(v['args']):v for v in originals.values()}
    assert len(byargs)==len(originals)
    evidence={};series={};runs={}
    for t in tasks(tags,'action1199'):
        job=t['job'];args=t['args']
        x,meta=confirm(OUT,t);env,m,seed,d,arm,v,subset,mode=a.verify_args(args);op=args[-1]
        assert x['args']==args and x['pins']==pins(env,m,d)
        assert x['training']['change']==op and seed==meta['seed']and m==meta['model']
        base=byargs[tuple(args[:-1])];ds=x['training']
        assert ds['old']==base['inputs']and ds['keys']==base['inputs']['keys']
        assert ds['count']>0 and bool(ds['new_labels']!=ds['old_labels'])==(op in a.SWAP)
        assert bool(ds['prompts']==ds['old_prompts'])==(op in a.SWAP)
        assert x['state']['before']==base['state']['before']and x['budget']==base['budget']and x['device']==base['device']
        if op=='swap':
            assert ds['count']==ds['inventory']['eligible']
            assert ds['agreement_delta']==ds['count']*(1 if v=='none'else -1)
        y=np.stack([r.readout(env,OUT/job,view,panels[env][0],x['metrics'][view])for view in f.VIEWS],axis=1)
        runs[job]=dict(meta,original=base['job'],state=x['state'],outcomes=y.tolist())
        runs[base['job']]=base
        key=env,m,d,arm,mode,op
        cell=series.setdefault(key,{}).setdefault(seed,{})
        assert v not in cell
        cell[v]=(grid[env,m,d,arm,subset,v,mode][seed],y)
        evidence.setdefault(key,{}).setdefault(seed,{})[v]=dict(job=job,original=base['job'],
            old=ds['old_selected'],new=ds['new_selected'],prompts=ds['prompts'],positions=ds['selection'],
            slots=ds['count'],decisions=ds['decisions'],delta=ds['stats']['out']-ds['old']['stats']['out'])
    assert series
    return panels,series,evidence,runs
def estimate(env,y,ci):
    out={}
    for j,k in enumerate(r.COLUMNS[env]):
        lhs,rhs=y[:,:,0,j],y[:,:,1,j]
        scale=100 if k in ('ten','success','checkout')else 1
        out[k]={v:ci.effect(d,scale)for v,d in
            [('none',lhs),('cue',rhs),('interaction',lhs-rhs),('equal',(lhs+rhs)*.5)]}
    return out
def report(name,tags):
    panels,series,evidence,runs=collect(tags)
    results={};memo={};sens={}
    for key,fits in sorted(series.items()):
        env,m,d,arm,mode,op=key;seeds=sorted(fits)
        for s in seeds:
            assert set(fits[s])==set(f.VIEWS)
            left,right=(evidence[key][s][v]for v in f.VIEWS)
            assert left['delta']+right['delta']==0
            if op in a.SWAP:
                assert left['old']==right['new']and right['old']==left['new']
                assert left['positions']==right['positions']and left['slots']==right['slots']
        cells=np.array([[fits[s][v][j]for s in seeds]for j in (0,1)for v in f.VIEWS])
        assert cells.shape==(4,len(seeds),len(panels[env][1]),2,len(r.COLUMNS[env]))
        ci=Paired(panels[env][1],len(seeds),1199)
        z=contrasts(cells)
        stats={NAMES[k]:estimate(env,y,ci)for k,y in z.items()}
        for i,v in enumerate(f.VIEWS):
            stats['paired_'+v]={q:ci.change(cells[i+2,:,:,j,0],cells[i,:,:,j,0])for j,q in enumerate(f.VIEWS)}
        tag='/'.join(key);print(tag,seeds,[(v,round(stats['B']['success'][v]['mean'],3))for v in f.VIEWS],flush=True)
        results[tag]=dict(seeds=seeds,counts=cells[:,:,:,:,0].sum(axis=2).tolist(),
             means=cells.mean(axis=(1,2)).tolist(),evidence=evidence[key],contrasts=stats)
        memo[key]=dict(zip(seeds,z['B'],strict=True))
    for key,values in memo.items():
        env,m,d,arm,mode,op=key
        for newmode,newop in [('none',op),('cue','matched'),('cue','random'),('cue','swap')]:
            if newmode==mode and newop==op:continue
            if not ((mode=='cue'and newmode=='none'and op in a.SWAP)
                    or(mode==newmode and ((op=='hide'and newop in a.MASK)or(op in a.SWAP and newop=='swap')))):continue
            other=memo.get((env,m,d,arm,newmode,newop),{})
            common=sorted(set(values)&set(other))
            if not common:continue
            ci=Paired(panels[env][1],len(common),1199)
            delta=np.stack([values[s]-other[s]for s in common])
            sens['/'.join((*key,'minus',newmode,newop))]=dict(seeds=common,contrast=estimate(env,delta,ci))
    files=[Path(__file__),Path(r.__file__),Path(a.__file__),Path(f.__file__),INDEX,
           ROOT/'src/report1189.py',ROOT/'src/intervals1168.py',ROOT/'src/bxproof.py']
    freeze(OUT/(name+'.json'),dict(job=os.environ['SLURM_JOB_ID'],sources={p.name:sha(p)for p in files},
           units={env:z[1]for env,z in panels.items()},estimates=results,interactions=sens,
           runs=runs,columns=r.COLUMNS,cells=['solo','helped','edited_solo','edited_helped']))
if __name__=='__main__':report(sys.argv[1],sys.argv[2:])

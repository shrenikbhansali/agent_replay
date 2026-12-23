"""Paired results on complete WebShop orders. Read evaluation grouping labels only after execution."""
import sqlite3,sys,collections
from pathlib import Path
import numpy as np
import buyer1171 as b
from intervals1168 import Paired
from bxproof import tasks,confirm,read,load,sha,freeze,ROOT

def split(block,n):
    goals=b.sh.split('probe')if block=='probe'else dict(list(b.w.goals('development').items())[384:])
    return dict(list(goals.items())[:n])
def condense(rr):
    out=[]
    for z in rr:
        ss=z['steps']
        assert 1<=len(ss)<=b.CAP and 0.<=z['reward']<=1.
        assert (len(ss)==b.CAP and z['reward']==0)or z['settled']
        assert all(x['after']==y['before']for x,y in zip(ss,ss[1:]))
        out.append([int(z['reward']==1),z['reward'],len(ss),int(z['settled']),
                    sum(not v['legal']for v in ss),sum(v['suggested']for v in ss),sum(v['agrees']for v in ss)])
    return out
def report(tags):
    grid={};runs={};init={};labels={};devices={};block=n=None;starts=None
    for t in tasks(tags,'buyer1171'):
        job=t['job'];r,rec=confirm(b.OUT,t)
        m,arm,seed,panel,size=t['args']
        assert r['args']==t['args'] and r['pins']==b.pins(m)and m==rec['model']and rec['seed']==int(seed)
        if block is None:
            block,n=panel,int(size)
            goals=split(block,n);ident=list(map(b.hx,goals))
        assert (block,n)==(panel,int(size))
        assert r['state']['before']==init.setdefault((m,seed),r['state']['before'])
        assert devices.setdefault(m,r['device'])==r['device']
        if arm!='base':
            ds=r['training'];assert ds['labels']==labels.setdefault(seed,ds['labels'])
            assert ds['stats']['n']==3318 and ds['stats']['steps']==415 and ds['games']==324
            assert ds['matches']==ds['offered']==1296
            assert ds['shown']=={'independent':0,'advised':1296}.get(arm,648)
        data={}
        for view in ('none','cue'):
            rr=b.readrows(b.OUT/job/(view+'.jsonl.gz'))
            assert [x['key']for x in rr]==ident and b.metrics(rr)==r['metrics'][view]
            data[view]=condense(rr)
            first=[x['steps'][0]['before']for x in rr]
            if starts is None:starts=first
            assert starts==first
        runs[job]={**rec,'outcomes':data,'state':r['state']}
        rows=grid.setdefault((m,arm),{})
        assert seed not in rows
        rows[seed]={v:np.asarray(y)for v,y in data.items()}
    assert grid
    src=b.w.base.PUBLIC.parent/'train_goals.json'
    assert load(b.w.base.SPLIT)['sources'][str(src.relative_to(ROOT))]==sha(src)
    meta=load(src)
    labels=[b.w.norm(meta[k]['query'])for k in goals]
    uniq=sorted(set(labels));index=[uniq.index(q)for q in labels]
    controls={};summary={}
    if block=='probe'and n==384:
        assert len(uniq)==154
        probe=b.p.records('probe')
        assert list(goals)==[r['id']for r in probe]
        for name,rkey,ckey in [('XL','reward','cmds'),('LL','lexical','lex_cmds')]:
            controls[name]=[[int(x[rkey]==1),x[rkey],len(x[ckey])]for x in probe]
            summary[name]=dict(success=sum(x[0]for x in controls[name]),
                               reward=float(np.mean([x[1]for x in controls[name]])),actions=sum(x[2]for x in controls[name]))
    contrasts={};ref={}
    for m,arm in grid:
        seeds=sorted(grid[m,arm])
        ci=Paired(index,len(seeds),1171)
        for control,rs in controls.items():
            key='.'.join([m,arm,control])
            z=ref[key]=dict(seeds=seeds)
            for v in ('none','cue'):
                z[v]={}
                for j,k in enumerate(('success','reward','actions')):
                    lhs=np.stack([grid[m,arm][seed][v][:,j]for seed in seeds])
                    rhs=np.repeat(np.asarray(rs)[None,:,j],len(seeds),axis=0)
                    z[v][k]=ci.change(lhs,rhs,100 if j==0 else 1)
        for barm in ('advised','independent','half','early','late','base'):
            if arm==barm or(m,barm)not in grid:continue
            shared=sorted(set(seeds)&set(grid[m,barm]))
            if not shared:continue
            ci=Paired(index,len(shared),1171)
            z=contrasts['.'.join([m,arm,barm])]=dict(seeds=shared)
            for j,k in enumerate(('success','reward','actions','checkout','invalid')):
                cells=[np.stack([grid[m,a][seed][v][:,j]for seed in shared])for a in (arm,barm)for v in ('none','cue')]
                z[k]=ci.display(*cells,scale=100 if k in ('success','checkout')else 1)
    return dict(sources={f.name:sha(f)for f in (Path(__file__),ROOT/'src/bxproof.py',ROOT/'src/intervals1168.py',b.PLAN,src)},
        block=block,n=n,groups=len(uniq),units=index,controls=controls,baseline=summary,runs=runs,comparisons=contrasts,versus=ref)
if __name__=='__main__':
    name,*tags=sys.argv[1:]
    rec=report(tags)
    for job,v in rec['runs'].items():
        print(job,v['args'][:3],[(v['score'][k]['success'],round(v['score'][k]['reward'],4)) for k in ('none','cue')])
    for k,z in rec['comparisons'].items():
        if k.endswith('independent.advised'):
            print(k,*[v['interaction']['mean']for v in (z['success'],z['reward'])])
    freeze(b.OUT/(name+'.json'),rec)

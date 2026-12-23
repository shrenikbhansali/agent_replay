"""Report paired full episodes and responses to both alternative suggestions."""
import sqlite3,sys,os
from pathlib import Path
from collections import defaultdict
import numpy as np
import pair1207 as p
from pair1207 import probe,ROOT,OUT,PLAN,load,freeze,sha,hx
import report1198 as r
import report1206 as d
from bxproof import tasks,confirm
from intervals1168 import Paired
VIEWS=('none','cue')
def collect(tags):
    panels={};keys={};runs={};fixed={};prompts={};arms=defaultdict(dict)
    for t in tasks(tags,'pair1207'):
        job=t['job'];node=OUT/job
        info,meta=confirm(OUT,t)
        args=t['args'];env,m,seed,donor,arm,method=p.parse(args)
        assert meta['gpu']=='h200' and meta['seed']==seed and info['args']==args and meta['model']==m
        with d.configuration(env,m):assert info['pins']==p.pins(env,m,donor)
        ds=info['training'];invariants=ds['fixed']
        top=(env,m,donor,arm);key=top+(seed,)
        def same(k,value):
            assert fixed.setdefault((k,key),value)==value,k
        same('before',info['state']['before'])
        same('hardware',meta['device'])
        for name in ('targets','batches','eligible','games','decisions'):same(name,invariants[name])
        if method not in p.MODES:same('fixed',invariants)
        assert method==ds['change']
        if method=='reverse':assert ds['exchanges']==invariants['eligible']
        elif method=='half':assert 0<ds['exchanges']<invariants['eligible']
        else:assert ds['exchanges']==0
        if env not in keys:
            ids,g=r.units(env)
            rows=probe.e.records(env)
            assert ids==[v['key']for v in rows]
            elig=[s['status']=='eligible' for s in rows]
            sub=[k for ok,k in zip(elig,ids,strict=True)if ok]
            panels[env]=dict(groups=g,eligible=elig)
            keys[env]=(ids,hx(sub),len(sub))
        full,khash,n=keys[env]
        y=np.stack([r.readout(env,node,v,full,info['metrics'][v])for v in VIEWS],axis=1)
        counts=[];responses=[]
        for v in d.VIEWS:
            x=load(node/(v+'.json'));metric=info['probe'][v]
            assert x['keys']==khash and len(x['counts'])==n==metric['n']
            assert x['prompts']==metric['prompts']==prompts.setdefault((env,m,v),x['prompts'])
            assert np.array_equal(np.sum(x['counts'],axis=0),metric['sum'])
            counts.append(x['counts']);responses.append(x['responses'])
        probe_values=d.compute(counts,responses)
        run=dict(meta,outcomes=y.tolist(),probe=probe_values.tolist(),weights=info['state'],
                 padded=load(node/'bill.json')['padded'])
        assert seed not in arms[top+(method,)]and job not in runs
        runs[job]=run
        arms[top+(method,)][seed]=(y,probe_values)
    assert runs
    return panels,runs,arms
def analyze(panels,arms):
    memo={};effects={};cells={}
    def summarize(env,items):
        g=panels[env]['groups'];mask=panels[env]['eligible']
        eligible=[v for ok,v in zip(mask,g,strict=True)if ok]
        key=env,len(items)
        if key not in memo:
            memo[key]=(Paired(g,len(items),1207),Paired(eligible,len(items),1207))
        ci,sub=memo[key]
        y=np.stack([x[0]for x in items]);z=np.stack([x[1]for x in items])
        estimates={}
        for i,k in enumerate(r.COLUMNS[env]):
            factor=100 if k in ('success','checkout','ten')else 1
            a,b=y[:,:,0,i],y[:,:,1,i]
            estimates[k]={v:ci.effect(data,factor)for v,data in
                         [('none',a),('cue',b),('equal',(a+b)/2),('interaction',a-b)]}
        estimates['response']={name:sub.effect(z[:,:,j])for j,name in enumerate(d.COLS)}
        return estimates
    for group in sorted(set(x[:4]for x in arms)):
        methods={k[-1]:dct for k,dct in arms.items()if k[:4]==group}
        for arm,rows in sorted(methods.items()):
            title='/'.join((*group,arm));seeds=sorted(rows)
            data=[rows[k]for k in seeds]
            sc=summarize(group[0],data)
            cells[title]=dict(seeds=seeds,estimates=sc,counts=[y[:,:,0].sum(axis=0).astype(int).tolist()for y,_ in data],
                              both=[int(z[:,0].sum())for _,z in data])
            print(title,seeds,cells[title]['counts'],cells[title]['both'],flush=True)
        for j in ('reverse','half','shown','hidden'):
            for k in ('factual','shown','hidden'):
                if j==k or (j=='hidden' and k=='shown')or j not in methods or k not in methods:continue
                a,b=methods[j],methods[k]
                seeds=sorted(set(a)&set(b))
                if not seeds:continue
                delta=[tuple(x-y for x,y in zip(a[s],b[s],strict=True))for s in seeds]
                est=summarize(group[0],delta)
                effects['/'.join((*group,j+'_vs_'+k))]=dict(seeds=seeds,estimates=est)
                if j=='reverse'and k=='factual':
                    print('exchange',group,[round(est['success'][v]['mean'],2) for v in (*VIEWS,'interaction')],
                          round(est['response']['both']['mean'],2),flush=True)
    return cells,effects
def report(name,tags):
    panels,runs,arms=collect(tags)
    cells,effects=analyze(panels,arms)
    files=[Path(__file__),Path(p.__file__),Path(r.__file__),Path(d.__file__),ROOT/'src/bxproof.py',
           ROOT/'src/intervals1168.py',PLAN]
    freeze(OUT/(name+'.json'),dict(cells=cells,contrasts=effects,runs=runs,panels=panels,columns=r.COLUMNS,
             views=VIEWS,probe_columns=d.COLS,job=os.environ['SLURM_JOB_ID'],
             sources={str(k.relative_to(ROOT)):sha(k)for k in files}))
def test():
    y=np.zeros((10,2,5));z=np.zeros((8,len(d.COLS)))
    yy=y.copy();yy[:4,0,0]=1;yy[:2,1,0]=1
    zz=z.copy();zz[:3,0]=1
    a=('alf','m','test','A')
    c,b=analyze({'alf':dict(groups=list(range(10)),eligible=[True]*8+[False]*2)},
                {a+('reverse',):{1:(yy,z)},a+('factual',):{1:(y,zz)}})
    d0=b['alf/m/test/A/reverse_vs_factual']['estimates']
    assert d0['success']['interaction']['mean']==20 and d0['response']['both']['mean']==-37.5
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':test()
    else:report(sys.argv[1],sys.argv[2:])

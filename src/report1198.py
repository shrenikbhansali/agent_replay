"""Paired immediate and next-learner effects under fixed collector weights."""
import sqlite3,os,sys
from pathlib import Path
import numpy as np
import same1198 as w
from same1198 import g,ROOT,OUT,INDEX,a,b,VIEWS,sha,load,freeze
from bxproof import tasks,confirm,read
from trace499 import hx
from report1171 import condense
from intervals1168 import Paired
COLUMNS={'alf':['success','ten','cost','illegal','commands'],
         'shop':['success','reward','commands','checkout','illegal','offers','matches','cost']}
def units(env,acquire=False):
    if env=='alf':
        starts=a.st.design()[0]if acquire else a.u.panels()[0]
        groups=[a.h.parts(k)[1]for k in starts]
        assert len(set(groups))==(20 if acquire else 36)
    else:
        starts=b.sh.split('probe')if acquire else b.target()
        src=b.w.base.PUBLIC.parent/'train_goals.json'
        assert load(b.w.base.SPLIT)['sources'][str(src.relative_to(ROOT))]==sha(src)
        meta=load(src);groups=[b.w.norm(meta[k]['query'])for k in starts]
        assert len(set(groups))==(154 if acquire else 151)
    keys=sorted(set(groups))
    return list(map(hx,starts)),[keys.index(x)for x in groups]
def outcomes(env,rows,keys,summary=None):
    assert [x['key']for x in rows]==keys
    if env=='alf':
        if summary is not None:assert a.s.metrics(rows)==summary
        arr=[]
        for r in rows:
            n=len(r['steps']);win=int(r['win']);assert 0<n<=50
            bad=sum(int(x['cmd']not in x['menu'])if 'menu'in x else int(not x['legal'])for x in r['steps'])
            arr.append([win,int(win and n<=10),n if win else 50,bad,n])
    else:
        if summary is not None:assert b.b.metrics(rows)==summary
        arr=[v+[v[2]if v[0]else 15]for v in condense(rows)]
    assert len(arr[0])==len(COLUMNS[env])
    return np.asarray(arr,dtype=float)
def readout(env,node,v,keys,summary):
    rows=read(node/(v+'.jsonl'))if env=='alf'else b.b.readrows(node/(v+'.jsonl.gz'))
    return outcomes(env,rows,keys,summary)
def incoming():
    result={};bank=load(INDEX);assert bank['sources']==g.sources()
    for env,donors in g.DONORS.items():
        keys,groups=units(env,True);ci=Paired(groups,1,1198)
        result[env]=dict(groups=groups,settings={})
        for d in donors:
            for arm in ('A','I'):
                stats=bank['panels']['/'.join([env,d,arm,'common'])]['record'];y=[]
                for view in VIEWS:
                    if env=='alf':
                        job,rows=a.log.histories(d,view,load(a.INDEX)['node'])[arm]
                        assert job==stats['jobs'][view]
                        arr=outcomes(env,rows,keys)
                    else:
                        b.o.source(d,arm,view)
                        job=b.o.JOBS[d][arm];node=b.b.OUT/job
                        arr=readout(env,node,view,keys,load(node/'checked.json')['metrics'][view])
                    assert int(arr[:,0].sum())==stats['n'][view]
                    y.append(arr)
                assert int((y[0][:,0]*y[1][:,0]).sum())==stats['shared']
                gains={k:ci.change(y[1][:,i],y[0][:,i],100 if k in ('success','ten','checkout')else 1)
                          for i,k in enumerate(COLUMNS[env])}
                result[env]['settings'][d+'/'+arm]=dict(outcomes=np.stack(y,axis=1).tolist(),gains=gains)
                print(env,d,arm,'collection',round(gains['success']['mean'],2),flush=True)
    return result
def full_pins(env,m,donor):
    keys=w.pins(env,m,donor)
    if env=='alf'and m=='qwen3':keys=dict(keys,qwen_panel=sha(ROOT/'src/qwen_panel.py'),thinking=False)
    return keys
def fetch(tags):
    runs={};bank=load(INDEX);cores={};orders={};labels={};starts={};grid={};panels={}
    assert bank['sources']==g.sources()
    for t in tasks(tags,'same1198'):
        job=t['job'];node=OUT/job
        r,rec=confirm(OUT,t);args=t['args'];assert args==r['args']
        env,m,seed,donor,arm,view,subset,mode=w.verify_args(args)
        assert rec['model']==m and rec['seed']==seed
        assert r['pins']==full_pins(env,m,donor)
        ds=r['training'];entry=bank['panels']['/'.join([env,donor,arm,subset])]
        assert ds['stats']['n']==entry['samples'][view]['n']and ds['keys']==entry['record']['tasks'][view]
        assert ds['stats']['steps']==(ds['stats']['n']+7)//8
        assert ds['labels']==labels.setdefault((env,seed,donor,arm,view,subset),ds['labels'])
        assert ds['order']==orders.setdefault((env,seed,donor,arm,subset,view if subset=='all'else'*'),ds['order'])
        start=(r['state']['before'],r['device'],r['budget'])
        assert start==cores.setdefault((m,env,seed),start)
        if env not in panels:panels[env]=units(env)
        scores=np.stack([readout(env,node,v,panels[env][0],r['metrics'][v])for v in VIEWS],axis=1)
        key=(env,m,donor,arm,subset,view,mode)
        assert seed not in grid.setdefault(key,{})
        grid[key][seed]=scores
        runs[job]=dict(rec,state=r['state'],budget=r['budget'],outcomes=scores.tolist())
    return runs,panels,grid
def analyze(grid,panels):
    result={};summaries={};samplers={}
    for key,d in sorted(grid.items()):
        seeds=sorted(d);x=np.stack([d[k]for k in seeds])
        summaries['/'.join(key)]=dict(seeds=seeds,wins=x[:,:,:,0].sum(axis=1).tolist(),means=x.mean((0,1)).tolist())
        print('/'.join(key),seeds,summaries['/'.join(key)]['wins'],flush=True)
    for top in sorted(set(k[:-2]for k in grid)):
        env=top[0];groups=panels[env][1]
        def effect(name,terms):
            entries=[grid.get(top+(v,m),{})for _,v,m in terms]
            seeds=sorted(set.intersection(*(set(z)for z in entries)))
            if not seeds:return
            if (env,len(seeds))not in samplers:
                samplers[env,len(seeds)]=Paired(groups,len(seeds),1198)
            ci=samplers[env,len(seeds)]
            values=[np.stack([d[k]for k in seeds])for d in entries]
            output=dict(seeds=seeds,terms=terms)
            for j,col in enumerate(COLUMNS[env]):
                scale=100 if col in ('success','ten','checkout')else 1
                if len(values)==2:
                    l,r=values
                    assert terms[0][0]==1 and terms[1][0]==-1
                    output[col]=ci.display(l[:,:,0,j],l[:,:,1,j],r[:,:,0,j],r[:,:,1,j],scale)
                else:
                    delta=sum(z[:,:,:,j]*t[0]for z,t in zip(values,terms,strict=True))
                    x,y=delta[:,:,0],delta[:,:,1]
                    output[col]={v:ci.effect(q,scale)for v,q in
                        [('none',x),('cue',y),('interaction',x-y),('equal',(x+y)/2)]}
            label='/'.join(top+(name,))
            result[label]=output
            print(label,[round(output['success'][k]['mean'],2)for k in (*VIEWS,'interaction')],flush=True)
        for m in (*VIEWS,'mix'):
            effect('collection_'+m,[(1,'cue',m),(-1,'none',m)])
        for v in VIEWS:
            effect('withhold_'+v,[(1,v,'none'),(-1,v,'cue')])
            for z in VIEWS:effect('mix_'+v+'_vs_'+z,[(1,v,'mix'),(-1,v,z)])
        effect('as_recorded',[(1,'cue','cue'),(-1,'none','none')])
        effect('D',[(1,'cue','none'),(-1,'cue','cue'),(-1,'none','none'),(1,'none','cue')])
    return summaries,result
def test():
    panels={'alf':([],list(range(10)))}
    grid={};k=('alf','m','d','A','common')
    for v,u,x in [('cue','cue',3),('cue','none',8),('none','cue',6),('none','none',7)]:
        q=np.zeros((10,2,len(COLUMNS['alf'])));q[:x,0,0]=1;q[:9,1,0]=1
        grid[k+(v,u)]={42:q}
    _,out=analyze(grid,panels)
    r=out['/'.join(k+('D',))]['success']
    assert np.isclose(r['none']['mean'],40)and r['cue']['mean']==0
    print('Contrast check passed')
def main(name,tags):
    test()
    sources={str(p.relative_to(ROOT)):sha(p)for p in
             (Path(__file__),Path(w.__file__),Path(g.__file__),ROOT/'src/report1171.py',INDEX,g.PLAN,
              ROOT/'src/bxproof.py',ROOT/'src/intervals1168.py')}
    if name=='acquire':
        assert not tags
        out=dict(collectors=incoming())
    else:
        runs,panels,grid=fetch(tags);assert runs
        summary,contrasts=analyze(grid,panels)
        out=dict(units={k:v[1]for k,v in panels.items()},runs=runs,outcomes=summary,contrasts=contrasts)
    freeze(OUT/(name+'.json'),dict(out,job=os.environ['SLURM_JOB_ID'],columns=COLUMNS,sources=sources))
if __name__=='__main__':main(sys.argv[1],sys.argv[2:])

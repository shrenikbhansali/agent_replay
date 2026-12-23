"""Whole shopping outcomes, paired by held-out request, training seed and analysis-only query group."""
import sqlite3,sys
from pathlib import Path
import numpy as np
import shopnext1191 as s
import fixed1191 as fixed
from report1171 import condense
from intervals1168 import Paired
from bxproof import ROOT,load,sha,confirm,tasks,freeze
COLUMNS=('success','reward','actions','settled','illegal','offered','matched')
VIEWS=('none','cue')
def collect(tags):
    goals=s.target();ident=list(map(s.hx,goals))
    runs={};init={};device={};orders={};labels={};grid={};starts=None
    for t in tasks(tags,'shopnext1191'):
        job=t['job'];r,trace=confirm(s.OUT,t);m,seed,node,donor,arm,view,subset,mode=t['args']
        assert r['args']==t['args'] and trace['seed']==int(seed)and trace['model']==m
        assert r['pins']==s.pins(m,node)
        assert r['state']['before']==init.setdefault((m,seed),r['state']['before'])
        assert device.setdefault(m,r['device'])==r['device']
        ds=r['training']
        assert ds['labels']==labels.setdefault((node,view,arm,subset,seed),ds['labels'])
        if subset=='common':
            assert ds['games']==load(s.OUT/node/'checked.json')['panels'][view]['shared']
            assert ds['order']==orders.setdefault((node,view,seed),ds['order'])
            assert ds['stats']['n']==10*ds['games']
        assert ds['stats']['steps']==(ds['stats']['n']+7)//8
        if mode in VIEWS:assert ds['shown']==(ds['offered']if mode=='cue'else 0)
        values=[]
        for setting in VIEWS:
            rows=s.b.readrows(s.OUT/job/(setting+'.jsonl.gz'))
            assert s.b.metrics(rows)==r['metrics'][setting]
            assert [z['key']for z in rows]==ident
            first=[z['steps'][0]['before']for z in rows]
            if starts is None:starts=first
            assert first==starts
            values.append(condense(rows))
        scores=np.asarray(values,dtype=float).transpose(1,0,2)
        k=(donor,view,subset,m,arm,mode)
        assert seed not in grid.setdefault(k,{})
        grid[k][seed]=scores
        runs[job]=dict(trace,state=r['state'],outcomes=scores.tolist())
    assert runs
    raw=load(s.OUT/'simple_verified.json');first=load(s.OUT/'simple.json')
    assert raw['sources']==fixed.pins()and raw['goals']==s.hx(list(goals))
    assert raw['job']!=raw['original']==first['job']and raw['controls']==first['controls']
    assert raw['controls']['XL']['starts']==raw['controls']['LL']['starts']==s.hx(starts)
    controls={k:np.asarray(v['outcomes'])for k,v in raw['controls'].items()}
    src=s.w.base.PUBLIC.parent/'train_goals.json'
    assert load(s.w.base.SPLIT)['sources'][str(src.relative_to(ROOT))]==sha(src)
    meta=load(src);queries=[s.w.norm(meta[k]['query'])for k in goals]
    keys=sorted(set(queries));units=[keys.index(q)for q in queries]
    return runs,grid,controls,units
def analyze(grid,controls,units):
    paired={};terms={};versus={};outcomes={}
    def ci(n):
        if n not in paired:paired[n]=Paired(units,n,1191)
        return paired[n]
    for key,group in sorted(grid.items()):
        seeds=sorted(group);label='/'.join(key)
        values=np.stack([group[seed]for seed in seeds])
        outcomes[label]=dict(seeds=seeds,means=values.mean((0,1)).tolist(),wins=values[:,:,:,0].sum(axis=1).tolist())
        for name,control in controls.items():
            estimate={}
            for j,col in enumerate(COLUMNS[:4]):
                rhs=np.tile(control[:,j],(len(seeds),1))
                estimate[col]={v:ci(len(seeds)).change(values[:,:,i,j],rhs,100 if j==0 else 1)
                               for i,v in enumerate(VIEWS)}
            versus[label+'/'+name]=estimate
        print(label,seeds,outcomes[label]['wins'],values[:,:,:,1].mean((0,1)).round(4),flush=True)
    for top in sorted({k[:-2]for k in grid}):
        def compare(name,items):
            groups=[grid.get(top+(arm,mode),{})for coeff,arm,mode in items]
            common=sorted(set.intersection(*(set(g)for g in groups)))
            if not common:return
            vals=[np.stack([g[k]for k in common])for g in groups];sampler=ci(len(common))
            result=dict(seeds=common,terms=items)
            for j,col in enumerate(COLUMNS):
                scale=100 if j==0 else 1
                if len(vals)==2:
                    a,b=vals
                    result[col]=sampler.display(a[:,:,0,j],a[:,:,1,j],b[:,:,0,j],b[:,:,1,j],scale)
                else:
                    delta=sum(v[:,:,:,j]*term[0]for v,term in zip(vals,items,strict=True))
                    x,y=delta[:,:,0],delta[:,:,1]
                    result[col]={v:sampler.effect(row,scale)for v,row in
                                 [('none',x),('cue',y),('interaction',x-y),('equal',(x+y)/2)]}
            label='/'.join(top+(name,))
            terms[label]=result
            print(label,[[round(result[k][v]['mean'],4)for v in ('none','cue','interaction')]
                         for k in ('success','reward')],flush=True)
        for arm in ('A','I'):
            compare('withhold_'+arm,[(1,arm,'none'),(-1,arm,'cue')])
            for mode in VIEWS:compare('mix_vs_'+mode+'_'+arm,[(1,arm,'mix'),(-1,arm,mode)])
        for mode in VIEWS+('mix',):compare('I_vs_A_'+mode,[(1,'I',mode),(-1,'A',mode)])
        compare('D',[(1,'A','none'),(-1,'A','cue'),(-1,'I','none'),(1,'I','cue')])
    assert terms
    return outcomes,terms,versus
def report(name,tags):
    runs,grid,controls,units=collect(tags)
    outcomes,terms,versus=analyze(grid,controls,units)
    sources={f.name:sha(f)for f in (Path(__file__),Path(s.__file__),s.o.PLAN,ROOT/'src/report1171.py',
            ROOT/'src/intervals1168.py',ROOT/'src/bxproof.py',s.OUT/'simple_verified.json',Path(fixed.__file__))}
    freeze(s.OUT/(name+'.json'),dict(runs=runs,sources=sources,units=units,groups=len(set(units)),columns=COLUMNS,
           outcomes=outcomes,contrasts=terms,comparisons=versus,controls={k:v.tolist()for k,v in controls.items()}))
if __name__=='__main__':report(sys.argv[1],sys.argv[2:])

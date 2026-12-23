"""Paired retention and transfer after a continuing agent replays its own successes."""
import sqlite3,sys,os
from collections import defaultdict
from pathlib import Path
import numpy as np
import continue1203 as c
import report1198 as r
from continue1203 import w,a,b,h,hx,OUT,PLAN,VIEWS
from bxproof import ROOT,load,sha,freeze,confirm,tasks,read
from intervals1168 import Paired
def recall(env):
    starts=h.retain(env)
    if env=='alf':
        groups=[a.h.parts(k)[1]for k in starts]
    else:
        path=b.w.base.PUBLIC.parent/'train_goals.json'
        assert sha(path)==load(b.w.base.SPLIT)['sources'][str(path.relative_to(ROOT))]
        catalog=load(path)
        assert all(catalog[k]['instruction_text']==goal for k,goal in starts.items())
        groups=[b.w.norm(catalog[k]['query'])for k in starts]
    assert len(groups)==64 and len(set(groups))>1
    idx=sorted(set(groups))
    return list(map(hx,starts)),[idx.index(x)for x in groups]
def fullpins(env,m,tag=None,job=None):
    d=c.pins(env,m,tag,job)if tag else h.pins(env,m)
    if env=='alf'and m=='qwen3':d.update(qwen_panel=sha(ROOT/'src/qwen_panel.py'),thinking=False)
    return d
def parents(tags):
    table={};series={};starts={}
    for t in tasks(tags,'harvest1203'):
        job=t['job'];info,meta=confirm(OUT,t)
        env,donor,arm,parent,bank=c.parent(t['tag'],job)
        assert parent==info and t['args']==info['args'] and info['pins']==fullpins(env,donor)
        keys,groups=r.units(env,True)
        assert keys==list(map(hx,h.acquisition(env)))
        x=[r.readout(env,OUT/job,v,keys,info['metrics'][v])for v in VIEWS]
        for v,mat in zip(VIEWS,x,strict=True):assert int(mat[:,0].sum())==bank['archive'][v]['n']
        assert int(x[0][:,0]@x[1][:,0])==bank['shared']
        sampler=Paired(groups,1,1203)
        diff={col:sampler.change(x[1][:,j],x[0][:,j],100 if col in ('success','ten','checkout')else 1)
               for j,col in enumerate(r.COLUMNS[env])}
        series[job]=dict(meta,state=info['state'],archive=bank,groups=groups,
            receipt=sha(OUT/job/'histories.json'),outcomes=np.stack(x,axis=1).tolist(),changes=diff)
        table[job]=(env,donor,arm,info,bank)
        print('collector',t['tag'],job,env,donor,arm,[int(z[:,0].sum())for z in x],bank['shared'],flush=True)
    assert series
    return table,series
def gather(tags,table):
    starts={};labels={};matched={};grids=defaultdict(dict);runs={};panels={};units={}
    for t in tasks(tags,'continue1203'):
        job=t['job'];node=OUT/job;fact,rec=confirm(OUT,t)
        args=t['args'];tag,source,m,k,init,view,group,mode,rate=args
        assert source in table and args==fact['args']
        env,donor,arm,info,bank=table[source]
        seed={'alf':116800,'shop':119100}[env]+int(k)
        assert fact['seed']==rec['seed']==seed and m==rec['model']and env==fact['env']
        assert t['gpu']=='h100'and fact['pins']==fullpins(env,m,tag,source)
        state=fact['state'];ds=fact['training']
        if init=='self':
            assert m==donor and state['before']==info['state']['after']
        if view=='skip':
            assert init=='self'and ds is None and state['before']==state['after']
        else:
            assert state['before']!=state['after']
            count=bank['archive'][view]['n'] if group=='all'else bank['shared']
            assert ds['games']==count
            if group=='common' or env=='alf':assert ds['stats']['n']==count*(8 if env=='alf'else 10)
            assert ds['stats']['steps']==(ds['stats']['n']+7)//8
            value=[ds['keys'],ds['order'],ds['labels'],ds.get('clipped',0),ds['stats']['out']]
            assert labels.setdefault((source,m,view,group,seed),value)==value
            if group=='common':
                assert ds['keys']==bank['alignment']
                assert ds['order']==matched.setdefault((source,m,seed),ds['order'])
        if env not in panels:
            future,retention=r.units(env),recall(env)
            assert not set(future[0])&set(retention[0])
            panels[env]=(future,retention)
            units[env]=dict(future=future[1],retention=retention[1])
        x=[]
        for v in (*VIEWS,'retain'):
            key=env,v=='retain'
            if env=='alf':rows=read(node/(v+'.jsonl'))
            else:rows=b.b.readrows(node/('retain/none.jsonl.gz' if v=='retain'else v+'.jsonl.gz'))
            initials=hx([z['steps'][0]['before']for z in rows])
            assert starts.setdefault(key,initials)==initials
            x.append(r.outcomes(env,rows,panels[env][int(v=='retain')][0],fact['metrics'][v]))
        new,old=np.stack(x[:2],axis=1),x[2]
        data=grids[source,m,init,view,group,mode,rate]
        assert k not in data
        data[k]=new,old
        runs[job]=dict(rec,weights=state,future=new.tolist(),retention=old.tolist())
        print('update',job,env,*args[2:],[int(y[:,0].sum())for y in x],flush=True)
    return grids,runs,units
def compare(table,grids,units):
    terms={};summary={};cache={}
    for key,values in sorted(grids.items()):
        source,m,init,view,group,mode,rate=key
        env,donor,arm,*_=table[source]
        label='/'.join([env,*key])
        ks=sorted(values)
        mat=np.stack([values[k][0]for k in ks])
        old=np.stack([values[k][1]for k in ks])
        summary[label]=dict(seeds=ks,means=mat.mean((0,1)).tolist(),retention=old.mean((0,1)).tolist(),
            counts=mat[:,:,:,0].sum(1).astype(int).tolist(),remembered=old[:,:,0].sum(1).astype(int).tolist())
        def against(name,other,constant=False):
            if other not in grids:return
            reference=grids[other]
            seeds=ks if constant else sorted(set(ks)&set(reference))
            if not seeds:return
            def arr(side):
                return np.stack([values[k][side]-reference['1'if constant else k][side] for k in seeds])
            x,y=arr(0),arr(1)
            speckey=(env,len(seeds))
            if speckey not in cache:
                cache[speckey]=[Paired(units[env][v],len(seeds),1203)for v in ('future','retention')]
            ci,ret=cache[speckey]
            estimates={}
            for j,col in enumerate(r.COLUMNS[env]):
                solo,helped=x[:,:,0,j],x[:,:,1,j]
                scale=100 if col in ('success','ten','checkout')else 1
                estimates[col]={v:ci.effect(t,scale)for v,t in [('none',solo),('cue',helped),
                                           ('interaction',solo-helped),('equal',(solo+helped)/2)]}
                estimates[col]['retain']=ret.effect(y[:,:,j],scale)
            terms[label+'/'+name]=dict(seeds=seeds,control=other,**estimates)
            print(label,name,[round(estimates['success'][q]['mean'],2) for q in ('none','cue','retain')],flush=True)
        if view=='skip':continue
        if init=='self':against('update',(source,m,'self','skip','all','none','0.0001'),True)
        if mode in ('none','mix'):against('vs_visible',(source,m,init,view,group,'cue',rate))
        if mode=='mix':against('vs_hidden',(source,m,init,view,group,'none',rate))
        if view=='cue':against('vs_solo_collection',(source,m,init,'none',group,mode,rate))
        if init=='self':against('vs_fresh',(source,m,'fresh',view,group,mode,rate))
        if rate!='0.0001':against('vs_full_rate',(source,m,init,view,group,mode,'0.0001'))
    return summary,terms
def test():
    for env in ('alf','shop'):
        ids,groups=recall(env)
        assert len(ids)==len(set(ids))==64 and not set(ids)&set(r.units(env,True)[0])
        print(env,len(groups),len(set(groups)))
    z=np.zeros((10,2,5));p=np.zeros((6,5));a=z.copy();a[:4,0,0]=1
    guide={('1','o37','self','skip','all','none','0.0001'):{'1':(z,p)},
           ('1','o37','self','cue','all','cue','0.0001'):{'1':(z,p),'2':(z,p)},
           ('1','o37','self','cue','all','none','0.0001'):{'1':(a,p),'2':(z,p)}}
    summary,terms=compare({'1':('alf','o37','A')},guide,{'alf':{'future':list(range(10)),'retention':list(range(6))}})
    assert len(terms)==3
    assert terms['alf/1/o37/self/cue/all/none/0.0001/update']['success']['none']['mean']==20
def report(name,tags):
    table,collect=parents(tags)
    grids,runs,units=gather(tags,table)
    cells,effects=compare(table,grids,units)
    src={str(p.relative_to(ROOT)):sha(p)for p in [Path(__file__),Path(c.__file__),Path(h.__file__),Path(r.__file__),
         ROOT/'src/report1171.py',ROOT/'src/intervals1168.py',ROOT/'src/bxproof.py',PLAN]}
    freeze(OUT/(name+'.json'),dict(sources=src,collectors=collect,columns=r.COLUMNS,units=units,runs=runs,
           cells=cells,changes=effects,job=os.environ['SLURM_JOB_ID']))
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':test()
    else:report(sys.argv[1],sys.argv[2:])

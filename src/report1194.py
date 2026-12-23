"""Compare executable programs with the same draft, target or training view on the same schemas."""
import os,sys,sqlite3
from pathlib import Path
import numpy as np
import student1194 as u
from student1194 import b,a,ROOT,OUT,sha,hx,load
from bxproof import freeze,tasks,confirm
from intervals1168 import Paired
COLS=('success','tolerant','valid','tokens','truncated')
def matrix(grades,tokens,eos):
    return np.asarray([[int(row['success']),int(row['tolerant']),int(row['valid']),len(y),int(eos!=y[-1])]
                        for row,y in zip(grades,tokens,strict=True)],dtype=float)
def bases():
    goals=a.d.inputs()['goals'];index=[i for i,g in enumerate(goals)if g['pool']=='probe']
    data={};empty=None;records={}
    for task in b.sources():
        inf,out=confirm(a.OUT,task)
        job=task['job'];node=a.OUT/job;m=out['model']
        assert inf['pins']==a.pins(m)and inf['args']==task['args']
        scores,summary=a.get_scores(node,goals,inf,out['check'])
        seq=a.read(node/'draft.jsonl.gz')
        stop=load(node/'environment.json')['stop']
        arr=matrix(scores['draft'],seq,stop)[index]
        flags=[int(scores['draft'][i]['empty'])for i in index]
        if empty is None:empty=flags
        assert empty==flags
        data[m]=arr
        records[job]=dict(out,receipt=sha(node/'scores.json'),summary=summary['scores'],outcomes=arr.tolist())
    return [goals[i]for i in index],data,records,empty
def collect(tags,goals):
    totals={};grid={};init={};labels={};train={};deploy={};devices={};orders={}
    for task in tasks(tags,'student1194'):
        r,rec=confirm(OUT,task)
        job=task['job'];node=OUT/job
        m,seed,group,target,adviser,mode=task['args']
        assert task['args']==r['args']and m==rec['model']and int(seed)==rec['seed']
        assert r['pins']==u.pins(m)
        assert rec['device']==devices.setdefault(m,rec['device'])
        assert r['state']['before']==init.setdefault((m,seed),r['state']['before'])
        if target!='base':
            ds=r['training']
            assert ds['order']==orders.setdefault((group,seed),ds['order'])
            assert ds['labels']==labels.setdefault((group,target,seed),ds['labels'])
            assert ds['prompts']==train.setdefault((group,adviser if mode!='none'else'',mode,seed),ds['prompts'])
            assert ds['stats']['n']==load(b.INDEX)['stats'][group]['n']
        scores,report=a.get_scores(node,goals,r,rec['check'])
        stop=load(node/'environment.json')['stop']
        cells=[]
        for v in ('none','cue'):
            k=(m,adviser if v=='cue'else'')
            assert r['metrics'][v]['inputs']==deploy.setdefault(k,r['metrics'][v]['inputs'])
            ys=a.read(node/(v+'.jsonl.gz'))
            cells.append(matrix(scores[v],ys,stop))
        cells=np.stack(cells,axis=1)
        key=(m,group,adviser,target,mode)
        assert seed not in grid.setdefault(key,{})
        grid[key][seed]=cells
        totals[job]=dict(rec,receipt=sha(node/'scores.json'),state=r['state'],summary=report['scores'],outcomes=cells.tolist())
    return totals,grid
def compare(grid,base,groups,empty):
    cache={};terms={};versus={};summary={}
    keep=np.asarray(empty)==0
    def sampler(n,mask=False):
        if (n,mask)not in cache:
            labels=np.asarray(groups)[keep]if mask else groups
            cache[n,mask]=Paired(labels,n,1194)
        return cache[n,mask]
    def measure(x):
        ci=sampler(len(x))
        answers={}
        for j,k in enumerate(COLS):
            a0,a1=x[:,:,0,j],x[:,:,1,j]
            sc=1 if k=='tokens'else 100
            answers[k]={tag:ci.effect(t,sc)for tag,t in [('none',a0),('cue',a1),
                              ('interaction',a0-a1),('equal',(a0+a1)/2)]}
        # Apply the boolean index after projecting the metric. A combined
        # advanced index transposes the request and fit axes in NumPy.
        y=x[:,:,:,0][:,keep,:]
        assert y.shape==(len(x),int(keep.sum()),2)
        y0=y[:,:,0];y1=y[:,:,1];ci=sampler(len(y),True)
        answers['nonempty']={v:ci.effect(z)for v,z in [('none',y0),('cue',y1),('interaction',y0-y1)]}
        return answers
    for key,vals in sorted(grid.items()):
        m,group,adviser,target,mode=key
        seeds=sorted(vals);first=base[adviser][None,:]
        y=np.stack([vals[k]for k in seeds]);label='/'.join(key)
        summary[label]=dict(seeds=seeds,means=y.mean(axis=(0,1)).tolist(),correct=y[:,:,:,0].sum(axis=1).tolist())
        pair=measure(y-first[:,:,None,:]);d=first[:,:,None,0]
        plus=((y[:,:,:,0]==1)&(d==0)).sum(axis=1)
        minus=((y[:,:,:,0]==0)&(d==1)).sum(axis=1)
        assert np.allclose(plus-minus,y[:,:,:,0].sum(axis=1)-first[:,:,0].sum())
        versus[label]=dict(seeds=seeds,unfiltered_draft=adviser,rescues=plus.tolist(),spoiled=minus.tolist(),effects=pair)
        print(label,summary[label]['correct'],flush=True)
    def contrast(name,items):
        terms_here=[grid.get(k,{})for w,k in items]
        seeds=sorted(set.intersection(*(set(t)for t in terms_here)))
        if not seeds:return
        delta=sum(w*np.stack([grid[k][s]for s in seeds])for w,k in items)
        answers=measure(delta)
        assert name not in terms
        terms[name]=dict(seeds=seeds,terms=items,**answers)
        if name.endswith('/D')or 'exchange'in name:
            print(name,seeds,[round(answers['success'][k]['mean'],2)for k in ('none','cue','interaction')])
    for m,group,adv in sorted(set(k[:3]for k in grid)):
        top=(m,group,adv)
        prefix='/'.join(top)
        def entry(target,mode):return top+(target,mode)
        targets=sorted({k[3]for k in grid if k[:3]==top})
        for target in targets:
            for lhs,rhs in [('none','cue'),('mix','none'),('mix','cue')]:
                contrast(prefix+'/'+target+'/'+lhs+'-'+rhs,[(1,entry(target,lhs)),(-1,entry(target,rhs))])
            for v in ('none','cue','mix'):
                if target=='ref'and group==adv:
                    contrast(prefix+'/selection/'+v,[(1,entry(target,v)),(-1,(m,group+'_all',adv,target,v))])
        other='ref'if group!='both'else ('qwen3'if adv=='o37'else'o37')
        for mode in ('none','cue','mix'):
            contrast(prefix+'/alternative-'+mode,[(1,entry(adv,mode)),(-1,entry(other,mode))])
        contrast(prefix+'/D',[(1,entry(adv,'none')),(-1,entry(adv,'cue')),
                              (-1,entry(other,'none')),(1,entry(other,'cue'))])
    for m in sorted(set(k[0]for k in grid)):
        keys=lambda v:[(sign*.5,(m,'both',adv,target,v))for adv in b.MODELS for target in b.MODELS
                        for sign in [1 if target==adv else -1]]
        contrast(m+'/exchange-match',keys('cue'))
        contrast(m+'/exchange-D',keys('none')+[(-w,k)for w,k in keys('cue')])
    return terms,versus,summary
def run(name,tags):
    goals,base,records,empty=bases();names=sorted(set(z['db']for z in goals))
    groups=[names.index(z['db'])for z in goals]
    assert len(names)==30 and len(goals)==1063 and sum(empty)==28
    totals,grid=collect(tags,goals)
    assert len(grid)>0 or name=='drafts'
    terms,versus,summary=compare(grid,base,groups,empty)
    sources={p.name:sha(p)for p in [Path(__file__),Path(a.__file__),Path(b.__file__),Path(u.__file__),
              b.INDEX,b.PLAN,a.d.PLAN,ROOT/'src/intervals1168.py',ROOT/'src/bxproof.py']}
    freeze(OUT/(name+'.json'),dict(sources=sources,columns=COLS,group=groups,empty=empty,
            drafts=records,students=totals,estimates=terms,versus_drafts=versus,summary=summary))
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])

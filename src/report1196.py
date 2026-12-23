"""Symmetric WebShop action exchanges on fixed lesson histories, verified against original receipts."""
import sys,sqlite3
from pathlib import Path
import numpy as np
import report1191 as original
import shopfork1196 as f
from intervals1168 import Paired
from bxproof import ROOT,load,read,confirm,tasks,sha,freeze
from report1171 import condense
from report1189 import TERMS,contrasts
def cells(tags):
    runs,grid,ref,units=original.collect(tags)
    baseline={tuple(t['args']):t for t in runs.values()}
    tasksets={};checks={}
    goals=list(map(f.hx,f.s.target()))
    first=load(f.s.OUT/'simple_verified.json')['controls']['XL']['starts']
    all_runs={}
    for t in tasks(tags,'shopfork1196'):
        job=t['job'];info,out=confirm(f.OUT,t)
        m,seed,node,donor,arm,view,subset,practice,edit=t['args']
        key=tuple(t['args'][:-1]);prior=baseline[key]
        assert list(key)==info['args']and info['pins']==f.pins(m,node)
        assert info['state']['before']==prior['state']['before']and prior['device']==out['device']
        meta=out['inputs'];base=prior['inputs']
        assert meta['original']==base and meta['order']==base['order']
        assert meta['labels']!=base['labels']and meta['edit']==edit
        assert meta['stats']['inp']==base['stats']['inp']
        assert meta['stats']['steps']==base['stats']['steps']
        expected=load(f.INDEX)['panels'][donor+'/'+view]['sets'][edit]
        assert meta['count']==expected['slots']and meta['positions']==expected['hash']
        assert meta['matches']-base['matches']==(expected['A']-expected['I'])*(1 if arm=='I'else -1)
        scores=[]
        for v in original.VIEWS:
            rows=f.b.readrows(f.OUT/job/(v+'.jsonl.gz'))
            assert f.b.metrics(rows)==info['metrics'][v]
            assert [x['key']for x in rows]==goals
            assert f.hx([z['steps'][0]['before']for z in rows])==first
            scores.append(condense(rows))
        scores=np.asarray(scores,dtype=float).transpose(1,0,2)
        all_runs[prior['job']]=prior
        all_runs[job]=dict(out,state=info['state'],outcomes=scores.tolist())
        k=(donor,view,subset,m,practice,edit)
        check=checks.setdefault(k,{}).setdefault(seed,{})
        assert arm not in check
        check[arm]=dict(edited=job,source=prior['job'],delta=meta['stats']['out']-base['stats']['out'])
        tasksets.setdefault(k,{}).setdefault(seed,{})[arm]=(grid[k[:4]+(arm,practice)][seed],scores)
    return tasksets,all_runs,checks,units
def score(x,ci):
    terms={}
    for j,col in enumerate(original.COLUMNS):
        a,b=x[:,:,0,j],x[:,:,1,j]
        terms[col]={name:ci.effect(y,100 if j==0 else 1)
                      for name,y in (('none',a),('cue',b),('interaction',a-b),('equal',(a+b)/2))}
    return terms
def report(name,tags):
    by,runs,checks,units=cells(tags)
    estimates={};cache={}
    for key,records in sorted(by.items()):
        seeds=sorted(records)
        assert all(set(q)=={'I','A'}for q in records.values())
        for s in seeds:assert sum(x['delta']for x in checks[key][s].values())==0
        y=np.asarray([[records[s][arm][i]for s in seeds]for i in (0,1)for arm in ('I','A')])
        assert y.shape==(4,len(seeds),384,2,len(original.COLUMNS))
        ci=Paired(units,len(seeds),1196)
        c=contrasts(y);values={k:score(z,ci)for k,z in c.items()}
        cache[key]=dict(zip(seeds,c['B'],strict=True))
        label='/'.join(key)
        shifts={arm:{v:ci.change(y[i+2,:,:,j,0],y[i,:,:,j,0])for j,v in enumerate(original.VIEWS)}
                         for i,arm in enumerate(('I','A'))}
        estimates[label]=dict(seeds=seeds,checks=checks[key],wins=y[:,:,:,:,0].sum(axis=2).tolist(),
                       means=y.mean(axis=(1,2)).tolist(),contrasts=values,transitions=shifts)
        print(label,seeds,[[round(values['B'][v][mode]['mean'],4)for mode in ('none','cue','interaction')]
                              for v in ('success','reward')],flush=True)
    interactions={}
    for key,values in cache.items():
        if key[-2]!='cue':continue
        other=cache.get(key[:-2]+('none',key[-1]),{})
        seeds=sorted(set(other)&set(values))
        if not seeds:continue
        z=np.stack([values[s]-other[s]for s in seeds])
        interactions['/'.join(key)]=dict(seeds=seeds,contrasts=score(z,Paired(units,len(seeds),1196)))
    assert estimates
    sources={p.name:sha(p)for p in (Path(__file__),Path(f.__file__),f.PLAN,f.INDEX,Path(original.__file__),
                 ROOT/'src/report1171.py',ROOT/'src/report1189.py',ROOT/'src/bxproof.py',ROOT/'src/intervals1168.py')}
    freeze(f.OUT/(name+'.json'),dict(sources=sources,runs=runs,estimates=estimates,interactions=interactions,
                           columns=original.COLUMNS,units=units,terms=TERMS))
if __name__=='__main__':report(sys.argv[1],sys.argv[2:])

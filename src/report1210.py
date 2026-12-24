"""Evaluate paired episodes from a one-recommendation perturbation."""
import sqlite3,sys,os
from pathlib import Path
from collections import defaultdict
import numpy as np
import recover1210 as w
from recover1210 import ROOT,OUT,PLAN,load,sha,freeze,hx
from bxproof import tasks,confirm
import report1198 as r
from report1206 import configuration
from intervals1168 import Paired
def collect(tags):
    arms=defaultdict(dict);panels={};runs={};keys={};devices={};origins={}
    for task in tasks(tags,'recover1210'):
        job=task['job'];node=OUT/job;args=task['args']
        info,meta=confirm(OUT,task)
        env,m,seed,src,frozen=w.origin(args)
        assert (m,seed,src['device'])==(meta['model'],meta['seed'],meta['device'])
        group,tag,source,alt=args
        assert task['gpu']==w.BACKENDS[group][2]
        with configuration(env,m):assert info['pins']==w.pins(args,src)
        assert info['source']==src['args']and info['state']==src['state']and info['training']==src['training']
        if group=='match':
            s,prior=w.u.ref(src['args'])
            assert s==seed and prior['state']==src['state']
            _,_,_,donor,arm,v,split,display=prior['args']
            assert split=='common'and v in ('cue','none')and display in ('cue','none')
            method=('help' if v=='cue' else 'solo')+('_shown' if display=='cue' else '_hidden')
        else:
            _,_,s,donor,arm,method=w.q.parse(src['args']);assert s==seed
        base=(env,m,group,donor,arm,alt)
        assert devices.setdefault(base,meta['device'])==meta['device']
        assert origins.setdefault((base[:-1],method,seed),source)==source
        if env not in keys:
            full,groups=r.units(env)
            pop=w.e.records(env)
            assert full==[q['key']for q in pop]
            eligible=[q['status']=='eligible'for q in pop]
            keys[env]=[k for k,ok in zip(full,eligible,strict=True)if ok]
            assert len(keys[env])=={'alf':212,'shop':383}[env]
            panels[env]=dict(eligible=eligible,groups=groups)
        values=[];acts=[]
        for v in ['cue',alt]:
            rows=w.b.b.readrows(node/(v+'.jsonl.gz'))
            values.append(r.outcomes(env,rows,keys[env],info['metrics'][v]))
            acts.append([q['steps'][int(env=='shop')]['cmd']for q in rows])
            canon=[hx(a if env=='alf'else a.lower())for a in acts[-1]]
            assert canon==load(frozen/(v+'.json'))['responses']
        changed=np.array([a!=b for a,b in zip(*acts,strict=True)])
        y=np.stack(values,axis=1)
        # A fixed click can agree with exactly one of the two displayed suggestions.
        # Confirm this first-decision difference; compare every remaining field exactly.
        difference=y[:,0]-y[:,1]
        if env=='shop':
            agree=np.array([int(q['steps'][1]['agrees']) for q in rows])
            cue=w.b.b.readrows(node/'cue.jsonl.gz')
            agree0=np.array([int(q['steps'][1]['agrees']) for q in cue])
            difference[:,r.COLUMNS[env].index('matches')]-=agree0-agree
        assert (difference[~changed]==0).all()
        assert changed.sum()==info['condition']['changed']and len(changed)==info['condition']['n']
        assert seed not in arms[base+(method,)]and job not in runs
        arms[base+(method,)][seed]=(y,changed.astype(float))
        runs[job]=dict(meta,source=src['args'],weights=info['state'],changed=changed.tolist(),values=y.tolist())
    assert runs
    return panels,arms,runs
def analyze(panels,arms):
    cells={};contrasts={};memo={}
    def ci(env,s):
        if (env,s)not in memo:
            row=panels[env]
            g=[k for k,ok in zip(row['groups'],row['eligible'],strict=True)if ok]
            memo[env,s]=Paired(g,s,1210)
        return memo[env,s]
    def unpack(c,seeds):
        return tuple(map(np.stack,zip(*(c[s]for s in seeds),strict=True)))
    def res(env,values,changed,primary):
        x=ci(env,len(values));answer={'changed':x.effect(changed)}
        for i,key in enumerate(r.COLUMNS[env]):
            scale=100 if key in ('success','ten','checkout')else 1
            a,b=values[:,:,0,i],values[:,:,1,i]
            answer[key]=dict(genuine=x.effect(a,scale),alternative=x.effect(b,scale),cost=x.change(a,b,scale))
            if primary and key=='success':
                answer[key].update(both=(a*b).sum(axis=1).astype(int).tolist(),
                         neither=((1-a)*(1-b)).sum(axis=1).astype(int).tolist(),
                         per_changed=float(100*(a-b).sum()/changed.sum())if changed.sum()else None)
        return answer
    for base in sorted(set(k[:-1]for k in arms)):
        cells0={k[-1]:v for k,v in arms.items()if k[:-1]==base}
        for name,v in sorted(cells0.items()):
            title='/'.join((*base,name))
            seeds=sorted(v)
            y,d=unpack(v,seeds)
            stats=res(base[0],y,d,True)
            cells[title]=dict(seeds=seeds,estimates=stats)
            print(title,seeds,'changed',int(d.sum()),'lost/gained',stats['success']['cost']['up'],
                  stats['success']['cost']['down'],'cost',round(stats['success']['cost']['mean'],3),flush=True)
        for j,k in [('help_shown','solo_shown'),('help_hidden','solo_hidden'),
                    ('help_shown','help_hidden'),('solo_shown','solo_hidden'),
                    ('factual','reverse'),('factual','half'),('factual','hidden'),('factual','shown')]:
            if j not in cells0 or k not in cells0:continue
            seeds=sorted(set(cells0[j])&set(cells0[k]))
            if not seeds:continue
            y,d=unpack(cells0[j],seeds);z,e=unpack(cells0[k],seeds)
            delta=res(base[0],y-z,d-e,False)
            title='/'.join((*base,j+'_vs_'+k))
            contrasts[title]=dict(seeds=seeds,estimates=delta)
            print(title,'diffs',round(delta['changed']['mean'],3),round(delta['success']['cost']['mean'],3),flush=True)
    return cells,contrasts
def test():
    base=('alf','qwen3','match','o37','A','left')
    y=np.zeros((8,2,len(r.COLUMNS['alf'])));z=y.copy()
    y[:3,0,0]=1;y[2:4,1,0]=1;z[0,0,0]=1
    mask=np.arange(8)<4
    p={'alf':dict(groups=list(range(9)),eligible=[True]*8+[False])}
    c,t=analyze(p,{base+('help_shown',):{1:(y,mask*1.),2:(y,mask*1.)},
                   base+('solo_shown',):{1:(z,(np.arange(8)==0)*1.)}})
    a=c['/'.join(base+('help_shown',))]['estimates']['success']
    assert a['per_changed']==25 and a['both']==[1,1]and a['neither']==[4,4]
    assert a['cost']['mean']==12.5 and a['cost']['up']==[2,2]and a['cost']['down']==[1,1]
    b,=t.values()
    assert b['seeds']==[1]and b['estimates']['changed']['mean']==37.5 and b['estimates']['success']['cost']['mean']==0
def report(name,tags):
    panels,arms,runs=collect(tags)
    cells,contrasts=analyze(panels,arms)
    refs=[Path(__file__),Path(w.__file__),PLAN,Path(r.__file__),
          ROOT/'src/bxproof.py',ROOT/'src/intervals1168.py',ROOT/'src/report1206.py']
    freeze(OUT/(name+'.json'),dict(panels=panels,runs=runs,cells=cells,contrasts=contrasts,
          columns=r.COLUMNS,order=['genuine','alternative'],job=os.environ['SLURM_JOB_ID'],
          sources={str(k.relative_to(ROOT)):sha(k)for k in refs}))
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':test()
    else:report(sys.argv[1],sys.argv[2:])

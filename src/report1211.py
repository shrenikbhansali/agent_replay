"""Report every turn with sparse repairs and their changes versus unmodified execution."""
import sqlite3,os,sys
import numpy as np
from pathlib import Path
from collections import defaultdict
import repair1211 as p
from repair1211 import OUT,ROOT,PLAN,load,freeze,sha,confirm,tasks,b,VIEWS
from report1206 import configuration
import report1198 as r
import bounds1211 as q
def fetch(tags):
    runs={};panels={};grids=[defaultdict(dict)for _ in range(3)]
    for task in tasks(tags,'repair1211'):
        job=task['job'];node=OUT/job
        row,meta=confirm(OUT,task)
        args=task['args']
        assert args==row['args']and meta['gpu']=='h100'
        spec,base,src=p.original(args)
        env,m,seed,donor,arm,log,group,mode=spec
        assert base['args']==row['source'] and (seed,m,base['device'])==(meta['seed'],meta['model'],meta['device'])
        with configuration(env,m):assert p.pins(args,spec,base)==row['pins']
        assert base['state']==row['state'] and base['training']==row['training']
        if env not in panels:panels[env]=r.units(env)
        keys,groups=panels[env]
        results=[];old=[]
        for v in VIEWS:
            prior=p.reference(env,src,v)
            new=b.b.readrows(node/(v+'.jsonl.gz'))
            merged=p.reconstruct(prior,new)
            y=r.outcomes(env,merged,keys,row['metrics'][v])
            x=r.outcomes(env,prior,keys,base['metrics'][v])
            audit=row['audit'][v]
            assert len(new)==audit['affected']
            assert sum(s['intervened']for z in new for s in z['steps'])==audit['repairs']
            i=r.COLUMNS[env].index('illegal')
            bad=x[:,i]>0
            assert not y[:,i].any()and len(new)==bad.sum()
            np.testing.assert_array_equal(y[~bad],x[~bad])
            lo,_,hi=q.envelope(x[:,0],bad).T
            assert np.all((lo<=y[:,0])&(y[:,0]<=hi))
            results.append(y);old.append(x)
        k=(env,m,donor,arm,group,log,mode)
        x=np.stack(old,axis=1);y=np.stack(results,axis=1)
        assert job not in runs and seed not in grids[0][k]
        for grid,val in zip(grids,(x,y,y-x),strict=True):grid[k][seed]=val
        runs[job]=dict(meta,source=row['source'],state=row['state'],audit=row['audit'],original=x.tolist(),outcomes=y.tolist())
    return runs,panels,grids
def report(name,tags):
    runs,panels,grids=fetch(tags);assert runs
    cases={}
    for case,g in zip(['before','after','change'],grids,strict=True):
        print(case,flush=True)
        means,contrasts=r.analyze(g,panels)
        cases[case]=dict(outcomes=means,contrasts=contrasts)
    paths=[Path(__file__),Path(p.__file__),Path(r.__file__),Path(q.__file__),PLAN,
           ROOT/'src/intervals1168.py',ROOT/'src/report1206.py',ROOT/'src/bxproof.py']
    freeze(OUT/(name+'.json'),dict(units={k:v[1]for k,v in panels.items()},runs=runs,views=VIEWS,columns=r.COLUMNS,
           cases=cases,job=os.environ['SLURM_JOB_ID'],sources={str(x.relative_to(ROOT)):sha(x)for x in paths}))
if __name__=='__main__':
    os.umask(0o077)
    report(sys.argv[1],sys.argv[2:])

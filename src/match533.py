"""Token-exact matches using lengths in the current training task. No diagnostic input access."""
import sqlite3
import time,itertools,warnings
import run503 as base
from super503 import ROOT,PANEL,ORDERS,MODELS,TASKS,sha,hx,put,public,encode,target,TRAIN,tok,load,os,sys,json,Path
BASE=ROOT/'results/program/533';MATCH=BASE/'pairs.json'
PLAN=ROOT/'notes/533_pre.md'
DRAWS=('1','2','3')
def pins():
    return {str(p.relative_to(ROOT)):sha(p)for p in [Path(__file__),PLAN,*base.paths()]}
def lengths(tr,records,task):
    known=load(PANEL)['counts'][task]
    src=encode(tr,records);ys=target(tr,records)
    assert hx([src,ys])==known['olmo7']['train']==known['olmo1']['train']
    a={r['id']:[len(x),len(y)]for r,(x,_),(y,_)in zip(records,src,ys)}
    assert len(a)==100
    return a
def choose(t,draw,items):
    import numpy as np
    from scipy.optimize import milp,Bounds,LinearConstraint
    keys=sorted(items,key=lambda v:hx(['533',t,draw,v]))
    a=np.asarray([items[k]for k in keys],dtype=np.int64)
    delta=(a-a.mean(0))/np.maximum(a.std(0),1.)
    pairs=[(i,j)for i in range(len(a))for j in range(i)if np.max(np.abs((delta[i]+delta[j])/2))<=.5]
    pairs.sort(key=lambda v:hx([draw,t,'anchor',v]))
    if not pairs:
        pairs=sorted(itertools.combinations(range(len(keys)),2),key=lambda v:np.max(np.abs(delta[v[0]]+delta[v[1]])))
    for z,(i,j)in enumerate(pairs[:180]):
        # Two observed items have been selected. Find 14 further IDs with exactly seven
        # times their joint input length and exactly seven times their joint target length.
        rest=[k for k in range(len(keys))if k not in (i,j)]
        b=np.array([14,*list(7*(a[i]+a[j]))])
        M=np.column_stack((np.ones(len(rest)),a[rest])).T
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            res=milp(np.zeros(len(rest)),integrality=1,bounds=Bounds(0,1),
               constraints=LinearConstraint(M,b,b),options=dict(node_limit=3000,threads=1,time_limit=1.2,random_seed=10533))
        if res.x is None:continue
        add=[k for k,x in zip(rest,res.x)if x>.5]
        if len(add)!=14 or not np.array_equal(a[add].sum(0),b[1:]):continue
        u=[keys[k]for k in (i,j)];v=u+[keys[k]for k in add]
        assert len(set(v))==16
        return dict(compact=u,diverse=v,input=int(a[[i,j]].sum(0)[0]*8),
               output=int(a[[i,j]].sum(0)[1]*8),tried=z+1,eligible=len(pairs))
    raise ValueError((t,draw))
def checks(doc):
    assert doc['pins']==pins()and doc['training']==sha(TRAIN)
    for d in DRAWS:
        for t in TASKS:
            r=doc['pairs'][d][t];u=r['compact'];v=r['diverse']
            assert len(u)==len(set(u))==2 and len(set(v))==len(v)==16 and set(u)<set(v)
            lengths=doc['lengths'][t]
            for k,ix in [('input',0),('output',1)]:
                assert sum(lengths[x][ix]for x in v)==r[k]==8*sum(lengths[x][ix]for x in u)
    return doc
def inventory():
    sys.path.insert(0,str(ROOT/'.skillscipy'))
    import scipy
    start=time.monotonic()
    source=public(TRAIN);tr=tok('olmo7')
    tables={t:lengths(tr,source[t],t)for t in TASKS}
    draws={d:{}for d in DRAWS}
    for t,l in tables.items():
        for d in DRAWS:draws[d][t]=choose(t,d,l)
        print(t,[draws[d][t]['tried']for d in DRAWS],round(time.monotonic()-start,1),flush=True)
    doc=checks(dict(pins=pins(),training=sha(TRAIN),lengths=tables,pairs=draws,scipy=scipy.__version__,
                     job=os.environ['SLURM_JOB_ID'],seconds=time.monotonic()-start))
    print('done',put(MATCH,doc))
if __name__=='__main__':
    os.umask(0o077);inventory()


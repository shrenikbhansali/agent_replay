"""Deliberate fixed-composition shifts and rematching on the four target tasks."""
import sys,os,json
from pathlib import Path
from math import comb
from fractions import Fraction as Q
from functools import lru_cache
import numpy as np
from rank2.transfer import LOCK,load,sha,TASKS,seed,paired,auc,save
from rank2.sources import experiments
from rank2.utility import utility

@lru_cache(None)
def block(p,f,u,v,a,b):
    # Given p positives and f negatives in this block, u and v STRICTLY below,
    # count selected passes x and failures y tied at the top.
    return sum((Q(x,y+x)*comb(p,x)*comb(f,y)*comb(u,a-x)*comb(v,b-y)
              for x in range(1,min(a,p)+1) for y in range(min(b,f)+1)),Q(0))

def strat_value(y,s,a,b):
    """Uniform independent grade-conditional slot samples (without replacement)."""
    P=int(sum(y));F=len(y)-P
    assert 0<=a<=P and 0<=b<=F and a+b>0
    order=np.argsort(s)
    low=0;u=0;v=0;wins=Q(0)
    for i in range(1,len(y)+1):
        if i==len(y) or s[order[i]]!=s[order[i-1]]:
            p=int(sum(y[order[low:i]]));f=i-low-p
            wins+=block(p,f,u,v,a,b)
            u+=p;v+=f;low=i
    assert u==P and v==F
    return wins/(comb(P,a)*comb(F,b))

def shift(t):
    pos=t.y.sum(1)
    r=t.subset((pos>=7)&(pos<=t.y.shape[1]-7))
    q=auc(r.y,r.s)
    def cond(a,b):
        return np.array([[float(strat_value(y,col,a,b)) for col in s.T] for y,s in zip(r.y,r.s)])
    d=dict(pair=q,uniform=utility(r.y,r.s,8),one_seven=cond(1,7),seven_one=cond(7,1))
    np.testing.assert_allclose(q,cond(1,1),atol=1e-14,rtol=0)
    order={k:np.flatnonzero(v.mean(0)>=v.mean(0).max()-1e-12).tolist() for k,v in d.items()}
    regret={k:{h:float(v.mean(0).max()-v.mean(0)[winner].mean()) for h,winner in order.items()} for k,v in d.items()}
    return dict(n=len(q),means={k:v.mean(0).tolist() for k,v in d.items()},leaders=order,loss=regret)

def audit(task):
    assert task in TASKS and LOCK.is_file()
    X=load(task,'selection').cached();t=load(task,'deployment').cached()
    assert X.models==t.models
    s=seed(task)+40000
    p=X.y.sum(1)
    x=X.subset((p>=2)&(p<=X.y.shape[1]-2))
    n=min(96,len(x.y))
    u,d=paired(t.y,t.s,8)
    u=u.mean(0);d=d.mean(0)
    def risk(a,b):
        return np.stack([a!=b,d[a,b],(u[a]-u[b])**2,u[b]-u[a]],axis=1).mean(0)
    reps=16;trials=1024
    rows=[]
    for i in range(reps):
        rng=np.random.default_rng(s+i)
        batch=[experiments(x,False,rng,64,n,'match') for _ in range(trials//64)]
        z={k:np.concatenate([b[k] for b in batch]) for k in batch[0]}
        rows.append({k:risk(z['orig'],z[k]) for k in z if k not in ['orig','cross_fresh','cross_all']})
    rematch={}
    for k in rows[0]:
        m=np.stack([r[k] for r in rows])
        rematch[k]=dict(mean=m.mean(0).tolist(),mcse=(m.std(0,ddof=1)/np.sqrt(reps)).tolist())
    report=dict(seed=s,task=task,job=os.environ['SLURM_JOB_ID'],lock=sha(LOCK),models=t.models,
        input=X.fingerprint(),test=t.fingerprint(),shift=shift(t),selection_shift=shift(X),
        reps=reps,trials=trials,eligible=len(x.y),questions=n,rematch=rematch,
        axes=['switch','different_grade','squared_utility_gap','new_minus_old_utility'])
    print(task,report['shift']['n'],report['shift']['leaders'],rematch['same_endpoints'],flush=True)
    return report

if __name__=='__main__':
    for task in sys.argv[1:]:
        save(Path(os.environ['RANK_PRIVATE'])/f'{task}_stress.json',audit(task))

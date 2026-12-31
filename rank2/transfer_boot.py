"""Stratified two-split bootstrap of the prespecified 96-call comparison."""
from pathlib import Path
from rank2.transfer import run_both,PAIR,MIX,LOCK,TASKS,seed,load,sha,bank,save,resample
from rank2.utility import utility
import json,sys,os
import numpy as np

def stats(d):
    return dict(mean=float(d.mean()),sd=float(d.std(ddof=1)),
        ci95=np.quantile(d,[.025,.975]).tolist(),
        ci9875=np.quantile(d,[.00625,.99375]).tolist())

def audit(task,path):
    assert task in TASKS
    assert json.loads(LOCK.read_text())['code']==sha(LOCK.parents[1]/'rank2/transfer.py')
    x=load(task,'selection').cached()
    t=load(task,'deployment').cached()
    assert x.models==t.models
    u=utility(t.y,t.s,8)
    base=seed(task)+30000
    banks=16;g=128;reps=1024
    rows=[]
    for i in range(banks):
        s=base+10*i
        rng=np.random.default_rng(s)
        sample=resample(rng,x.strata,g)
        test=u[resample(rng,t.strata,g)].mean(1)
        b=bank(x,8,s+1,128)
        choice=run_both(b,96,s+2,reps,sample,[PAIR])[...,0]
        freq=np.stack([(choice==j).mean(1) for j in range(u.shape[1])],2)
        contrasts=freq[:,1]-freq[:,0]
        gg=np.arange(g)[:,None]
        delta=test[gg,choice[:,:,1]]-test[gg,choice[:,:,0]]
        np.testing.assert_allclose(delta.mean(1),(contrasts*test).sum(1),atol=1e-14)
        rows.append(dict(test=test,prob=freq,joint=delta.mean(1),
           selection=contrasts@u.mean(0),half=delta[:,:reps//2].mean(1),
           mc=delta.var(1,ddof=1)/reps,regret=test.max(1)[:,None]-(test[:,None,:]*freq).sum(2)))
        if i%4==3: print(task,i+1,flush=True)
    raw={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    assert raw['regret'].min()>=-1e-12
    np.testing.assert_allclose(raw['regret'][:,0]-raw['regret'][:,1],raw['joint'],atol=1e-14)
    p=path/f'{task}_transfer_boot.npz'
    np.savez_compressed(p,**raw)
    z=dict(task=task,job=os.environ['SLURM_JOB_ID'],lock=sha(LOCK),input=x.fingerprint(),test=t.fingerprint(),
        seed=base,banks=banks,outer=banks*g,inner=reps,methods=[PAIR,MIX],sha256=sha(p),
        joint=stats(raw['joint']),selection=stats(raw['selection']),half=stats(raw['half']),
        rms_inner_se=float(np.sqrt(raw['mc'].mean())),
        room={name:stats(raw['regret'][:,i]) for i,name in enumerate([PAIR,MIX])})
    print(task,z['joint'],flush=True)
    save(path/f'{task}_transfer_boot.json',z)
if __name__=='__main__':
    for task in sys.argv[1:]:audit(task,Path(os.environ['RANK_PRIVATE']))

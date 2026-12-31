"""Frozen four-target test of coverage, leader portability and the budget curve."""
from collections import Counter
from pathlib import Path
import os,sys,json
import numpy as np
from rank2.source_transfer import source,seed,sha,ROOT,TASKS,predict
from rank2.panel import load
from rank2.cohort import split
from rank2.decision import resample,save,summarize
from rank2.utility import paired,auc
from rank2.trajectory import describe
from rank2.replay import bank,MEASURES,METHODS
LOCK=ROOT/'prereg/rank2_transfer_pilot.json'
SRC=ROOT/'prereg/rank2_transfer_source.json'
MIX='mixedSH'
PAIR='halvepair'
METHODS17=METHODS+[MIX]
BUDGETS=[96,48,192]

def run_both(b,budget,random,trials,rosters=None,methods=METHODS):
    """Shared RNG across interventions, modifying only pair eligibility."""
    orig=b.runs(budget,random,trials,methods,rosters)
    ip=MEASURES.index('pair')
    sel=b.costs[:,:,ip]
    old=sel.copy()
    try:
        mixed=b.costs[:,:,MEASURES.index('direct')]>0
        assert ((~mixed)|(sel==2)).all()
        sel[~mixed]=0
        addition=b.runs(budget,random,trials,[PAIR],rosters)
    finally:
        sel[:]=old
    return np.concatenate([orig,addition],axis=2)

def inventory(task):
    ids=split(task,'selection')
    if task!='math_extra':return {task:len(ids)}
    path=ROOT/'.bench/rank2/inputs/quant/data/items.jsonl'
    with path.open() as f:
        items={x['id']:x['source'] for x in map(json.loads,f)}
    return dict(Counter(items[i] for i in ids))

def choice(runs,u,d,w):
    mu=u.mean(0);matrix=d.mean(0)
    z=np.concatenate(runs,axis=0)
    out={};j=len(mu)
    for a,m in enumerate(METHODS17):
        f=np.bincount(z[:,a,0],minlength=j)/len(z)
        out[m]=dict(**summarize(f,mu,matrix),spent=z[:,a,1].mean(),completed=z[:,a,2].mean(),
                    uncompleted=z[:,a,3].mean(),curve=(f@w).tolist())
    i=METHODS17.index(MIX);h=METHODS17.index(PAIR)
    def gain(r):return (mu[r[:,i,0]]-mu[r[:,h,0]]).mean()
    gains=[gain(r) for r in runs]
    delta=mu[z[:,i,0]]-mu[z[:,h,0]]
    primary=dict(gain=delta.mean(),mcse=np.std(gains,ddof=1)/np.sqrt(len(gains)),
              changed=(z[:,i,0]!=z[:,h,0]).mean(),different=matrix[z[:,i,0],z[:,h,0]].mean(),
              gains_one=(delta>=.01).mean(),losses_one=(delta<=-.01).mean())
    assert abs(primary['gain']-out[MIX]['utility']+out[PAIR]['utility'])<1.e-12
    return dict(trials=len(z),methods=out,primary=primary)

def panel(task,pilot):
    assert task in TASKS and json.loads(SRC.read_text())==predict()
    if pilot:
        x=load(task,'pilot').cached()
        target=x
    else:
        rec=json.loads(LOCK.read_text())
        assert rec['source_sha256']==sha(SRC) and rec['code']==sha(Path(__file__))
        x=load(task,'selection').cached()
        target=load(task,'deployment').cached()
    src=predict()['sources'][source(task)]
    assert x.models==target.models and list(x.models)==src['models']
    n,t,j=target.s.shape
    s=seed(task)+(0 if pilot else 20000)
    curve=describe(target.y,target.s,target.models,target.strata,s+10 if not pilot else None)
    w=np.array(curve['utility'])
    u,d=paired(target.y,target.s,8)
    np.testing.assert_allclose(u.mean(0),w[:,7],atol=2e-13,rtol=0)
    q=np.nanmean(auc(target.y,target.s),axis=0)
    curve.update(auc=q.tolist(),auc_leader=np.flatnonzero(q>=q.max()-1e-12).tolist())
    h=curve['leaders'][1]
    gap=w.max(0)-w[h].mean(0)
    curve.update(f2_maximum_loss=gap.max(),f2_worst_k=int(gap.argmax())+1,
                 f2_loss_by_k=gap.tolist())
    rec=dict(task=task,source=source(task),seed=s,input=x.report(),target=target.report(),
             curve=curve,weights=inventory(task),bank_perms=128)
    if pilot:
        rec.update(paid=(x.y.size-x.report()['repeats'])*j,
            shrunk_utility=((n*w+100*np.array(src['utility']))/(n+100)).tolist(),
            shrunk_auc=((n*q+100*np.array(src['auc']))/(n+100)).tolist(),zero_change=0.)
        assert set(x.strata)==set(rec['weights'])
    else:
        rec.update(selection_curve=describe(x.y,x.s,x.models,x.strata),
            selection_auc=np.nanmean(auc(x.y,x.s),axis=0).tolist())
        assert Counter(x.strata)==Counter(rec['weights'])
    labs={q:[] for q in BUDGETS}
    for h in range(32):
        stream=s+100+10*h
        b=bank(x,8,stream,128)
        rosters=resample(np.random.default_rng(stream+1),x.strata,2048,rec['weights']) if pilot else None
        for cost in BUDGETS:
            count=4096 if cost==96 else 1024
            z=run_both(b,cost,stream+2,1 if pilot else count,rosters)
            labs[cost].append(z[:,0] if pilot else z[0])
        if (h+1)%8==0:
            now=choice(labs[96],u,d,w)
            print(task,'pilot' if pilot else 'test',h+1,now['primary'],flush=True)
            if pilot or now['primary']['mcse']<=.0005:break
    rec['banks']=h+1
    rec['results']={b:choice(lab,u,d,w) for b,lab in labs.items()}
    return rec

if __name__=='__main__':
    out=Path(os.environ['RANK_PRIVATE']); job=os.environ['SLURM_JOB_ID']
    kind=sys.argv[1]
    if kind=='pilot':
        assert len(sys.argv)==2 and not LOCK.exists()
        targets={task:panel(task,True) for task in TASKS}
        save(out/LOCK.name,dict(source_sha256=sha(SRC),code=sha(Path(__file__)),job=job,targets=targets))
    elif kind=='main':
        for task in sys.argv[2:]:
            x=panel(task,False)
            save(out/f'{task}_transfer.json',dict(**x,code=sha(Path(__file__)),lock=sha(LOCK),job=job))
    else:raise ValueError(kind)

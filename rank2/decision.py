"""Statistics shared by the forecast and held-out decision runs."""
import json
import os
from pathlib import Path
from collections import Counter
import numpy as np

from rank2.cohort import split, rb_rows
from rank2.panel import PRIMARY,ROOT,load
from rank2.utility import paired, auc, mix
from rank2.replay import bank, METHODS, FIELDS, MEASURES

K={'college_math':8,'gsm':8,'rb':4}
BUDGETS=(192,48,384)
CONTRASTS=[('halveearly','halvepair'),('halveearly','halve'),('direct','pair'),
           ('cross','match'),('halveearly','correct'),('early','direct'),
           ('halvepair','pair'),('halveearly','pair'),('mixpair','pair')]
def save(path,o):
    path=Path(path)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def resample(rng,strata,num,target=None):
    # Row strata are observed and fixed, including RB2 categories.
    groups=Counter(strata) if target is None else target
    assert set(strata)==set(groups)
    parts=[rng.choice(np.flatnonzero(strata==v),size=(num,n)) for v,n in sorted(groups.items())]
    return np.concatenate(parts,1).astype(np.int32)

def inventory(task):
    # Only hashes, grade mix and source metadata for selection. No model scores.
    counts=json.loads((ROOT/'rank2/evidence/labels.json').read_text())[task]['selection']
    if task=='rb':
        ref=rb_rows()
        target=Counter(ref[i]['subset'] for i in split(task,'selection'))
    else:
        target={('gsm8k-test' if task=='gsm' else task):counts['n']}
    assert sum(target.values())==counts['n']
    return counts,target

def moments(x):
    """Means, between and within covariance for exact one-pair sampling."""
    li=[]
    for y,s in zip(x.y,x.s):
        if y.min()==y.max():continue
        a=s[y==1];b=s[y==0]
        obs=(.5+.5*np.sign(a[:,None,:]-b[None,:,:])).reshape(-1,s.shape[1])
        mu=obs.mean(0)
        res=obs-mu
        li.append((mu,res.T@res/len(obs)))
    m,noise=map(np.stack,zip(*li))
    exact=auc(x.y,x.s)
    np.testing.assert_allclose(exact[np.isfinite(exact[:,0])],m,atol=1e-12)
    return m.mean(0),np.cov(m.T),noise.mean(0)

def gaussian(mu,var,seed,draws=131072):
    rng=np.random.default_rng(seed)
    v,q=np.linalg.eigh(var)
    assert v.min()>-1.e-10
    y=mu+rng.standard_normal((draws,len(mu)))@(q*np.sqrt(np.maximum(0,v))).T
    top=y>=y.max(1)[:,None]-1e-10
    return (top/top.sum(1)[:,None]).mean(0)

def summarize(p,mean,diff):
    assert np.isclose(p.sum(),1)
    return dict(freq=p.tolist(),switch=1-p@p,disagree=p@diff@p,
        utility=p@mean,regret=mean.max()-p@mean,within_half=float(p[mean>=mean.max()-.005].sum()))

def numbers(arr,u,d,methods=METHODS):
    # One replicate row per lab. Columns are methods and then measurement fields.
    assert arr.ndim==3 and arr.shape[1:]==(len(methods),len(FIELDS))
    j=u.shape[1];mu=u.mean(0);mat=d.mean(0)
    decisions=arr[:,:,0]
    result={}; contrast={}
    for i,m in enumerate(methods):
        p=np.bincount(decisions[:,i],minlength=j)/len(arr)
        info=summarize(p,mu,mat)
        for a,name in enumerate(FIELDS[1:],1):
            info[name]=arr[:,i,a].mean()
        result[m]=info
    for a,b in CONTRASTS:
        if a not in methods or b not in methods:continue
        ai=decisions[:,methods.index(a)]
        bi=decisions[:,methods.index(b)]
        delta=mu[ai]-mu[bi]
        assert np.isclose(delta.mean(),result[a]['utility']-result[b]['utility'])
        contrast[a+'-'+b]=dict(gain=delta.mean(),chosen_different=float((ai!=bi).mean()),
            grade_different=mat[ai,bi].mean(),mass_one_point_better=float((delta>=.01).mean()),
            mass_one_point_worse=float((delta<=-.01).mean()))
    return dict(methods=result,contrasts=contrast)

def estimates(runs,u,d):
    z=np.concatenate(runs,0)
    overall=numbers(z,u,d)
    pieces=[numbers(part,u,d) for part in runs]
    for family in ['methods','contrasts']:
        for k,info in overall[family].items():
            info['mcse']={h:float(np.std([r[family][k][h] for r in pieces],ddof=1)/np.sqrt(len(runs)))
                for h in info if h in ('gain','utility','disagree','switch','grade_different','chosen_different')}
    return overall

def forecast(task):
    k=K[task];base=4202600+PRIMARY.index(task)*10000
    x=load(task,'pilot').cached()
    tn,target=inventory(task)
    u,d=paired(x.y,x.s,k)
    seed=base
    mu,bt,wi=moments(x)
    n=96
    assert tn['mixed']>=n
    margin=np.diag(mu*(1-mu))/n
    joint=(wi+bt*(1-n/tn['mixed']))/n
    report=dict(task=task,k=k,seed=seed,models=x.models,pilot=x.report(),
        paid_full_pilot_calls=(x.y.size-x.report()['repeats'])*len(x.models),
        target_strata=target,selection=tn,utility=u.mean(0).tolist(),disagreement=d.mean(0).tolist(),
        diagnostic=dict(pair_mean=mu.tolist(),between=bt.tolist(),within=wi.tolist(),
            margin=summarize(gaussian(mu,margin,seed),u.mean(0),d.mean(0)),
            joint=summarize(gaussian(mu,joint,seed+1),u.mean(0),d.mean(0))))
    trials=2048;reps=8
    report.update(trials_per_rep=trials,permutations=128,reps=reps)
    outputs={b:[] for b in BUDGETS}
    for z in range(reps):
        s=seed+100+10*z
        b=bank(x,k,s,128)
        rosters=resample(np.random.default_rng(s+1),x.strata,trials,target)
        for budget in BUDGETS:
            outputs[budget].append(b.runs(budget,s+2,1,rosters=rosters)[:,0])
    report['predictions']={budget:estimates(output,u,d) for budget,output in outputs.items()}
    report['diagnostic']['resample']=report['predictions'][192]['methods']['pair']
    report['diagnostic']['zero_change']=0.
    print(task,'forecast pair switch',*[round(report['diagnostic'][m]['switch'],4) for m in ('margin','joint','resample')])
    print(task,'gain pp',[round(100*report['predictions'][b]['contrasts']['halveearly-halvepair']['gain'],3)
                            for b in BUDGETS])
    return report
if __name__=='__main__':
    for task in PRIMARY:
        save(Path(os.environ['RANK_PRIVATE'])/f'{task}_forecast.json',forecast(task))

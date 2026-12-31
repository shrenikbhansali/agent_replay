"""Locked tournament, bootstrap at the question level, Monte Carlo uncertainty."""
from pathlib import Path
import argparse,json,os
import numpy as np
from rank2.decision import (K,PRIMARY,METHODS,BUDGETS,CONTRASTS,ROOT,load,bank,save,
                            paired,resample,inventory,estimates,moments,auc,mix)
from rank2.acquire import sha
from rank2.utility import utility

def diagnostic(task,panel,k):
    mu,bt,wi=moments(panel)
    target=utility(panel.y,panel.s,k)
    mix_w=mix(panel.y,k)
    aligned=(np.nan_to_num(auc(panel.y,panel.s))*mix_w[:,None]).mean(0)
    return dict(pair_mean=mu.tolist(),between=bt.tolist(),within=wi.tolist(),
                mix_fraction=mix_w.mean(),mixed_pair_mean=(aligned/mix_w.mean()).tolist(),
                target_mean=target.mean(0).tolist(),pair_leader=int(mu.argmax()),
                weighted_leader=int(aligned.argmax()),direct_leader=int(target.mean(0).argmax()))

def fixed_cost(b):
    # Sum over fixed uniform slates with common assignments. Includes pure
    # slates with zero charges in both numerators and denominators.
    from rank2.replay import MEASURES
    direct=MEASURES.index('direct'); e=MEASURES.index('early'); g=MEASURES.index('blocks')
    full=b.costs[:,:,direct].astype(float)
    exact=b.costs[:,:,e].astype(float)
    groups=b.costs[:,:,g].astype(float)
    y=b.values[:,:,direct]
    assert np.all(exact<=groups) and np.all(groups<=full)
    info=[]
    for ix in (full>0,(full>0)&(y==1),(full>0)&(y==0),(y>0)&(y<1)):
        info.append(np.stack([ix.sum((0,1)),(ix*full).sum((0,1)),(ix*exact).sum((0,1)),(ix*groups).sum((0,1))]))
    return np.stack(info)

def ratios(rows):
    # groups x (n,total full,total exact,total block) x models
    cost=np.sum(rows,axis=0)
    answer={}
    for lab,tab in zip(('mixed','success','failure','top_tie'),cost):
        def calc(m):
            n,f,e,b=m
            return dict(n=int(n),full=f/n,early=e/n,blocks=b/n,early_saving=1-e/f,blocks_saving=1-b/f) if n else None
        answer[lab]=dict(per_judge=[calc(m) for m in tab.T],overall=calc(tab.sum(1)))
    return answer

def lock(task,raw=False):
    path=ROOT/'prereg/rank2_forecasts.json'
    models=json.loads(path.read_text())['panels'][task]['models']
    x=load(task,'selection')
    t=load(task,'deployment')
    assert list(x.models)==models and x.models==t.models
    if not raw:x=x.cached();t=t.cached()
    n,counts=inventory(task)
    assert len(x.y)==n['n'] and np.sum(x.y.min(1)!=x.y.max(1))==n['mixed']
    return x,t,sha(path)

def point(task,kind):
    x,t,digest=lock(task,raw=kind=='slot')
    base=5202600+PRIMARY.index(task)*10000
    k=x.y.shape[1] if kind=='full' else K[task]
    u,d=paired(t.y,t.s,k)
    test=diagnostic(task,t,k)
    rec=dict(task=task,k=k,kind=kind,seed=base,models=x.models,plan=digest,
        selection=x.report(),deployment=t.report(),
        diagnostic=diagnostic(task,x,k),diagnostic_deploy=test,
        disagreement=d.mean(0).tolist(),utility=u.mean(0).tolist())
    assert np.allclose(u.mean(0),test['target_mean'])
    budgetset=BUDGETS if kind=='main' else [192]
    reps=8; y={b:[] for b in budgetset}
    cost=[]
    for h in range(32):
        s=base+100+h*10
        bank0=bank(x,k,s,128,cache=kind!='slot')
        cost.append(fixed_cost(bank0))
        for budget in budgetset:
            # Share initial randomness at different costs within a replicate.
            runs=4096 if budget==192 else 1024
            y[budget].append(bank0.runs(budget,s+1,runs)[0])
        if (h+1)%8==0:
            scores=estimates(y[192],u,d)
            pr=scores['contrasts']['halveearly-halvepair']
            print(task,kind,'reps',h+1,'effect',pr['gain'],'MCSE',pr['mcse']['gain'],flush=True)
            if pr['mcse']['gain']<=.0005:break
    rec['estimates']={b:estimates(z,u,d) for b,z in y.items()}
    rec['replicates']=len(cost)
    rec['episodes']={b:sum(map(len,q)) for b,q in y.items()}
    rec['permutations']=128
    rec['charges']=ratios(cost)
    q=rec['estimates'][192]['methods']['pair']
    pred=json.loads((ROOT/'prereg/rank2_forecasts.json').read_text())['panels'][task]
    rec['forecast_errors']={label:dict(total_variation=.5*abs(np.array(q['freq'])-v['freq']).sum(),
        switch=abs(q['switch']-v['switch'])) for label,v in pred['diagnostic'].items() if label in ('margin','joint','resample')}
    rec['predicted']=pred['predictions']['192']['contrasts']['halveearly-halvepair']['gain']
    rec['realized']=pr['gain']
    return rec

def intervals(a):
    # Comparisons predeclared across three environments. Empirical percentile
    # intervals are descriptive for secondary contrasts even with wider tails.
    alphas=[.025/3,.025,.25,.5,.75,.975,1-.025/3]
    return dict(quantiles=alphas,values=np.quantile(a,alphas).tolist(),mean=a.mean(),se=a.std(ddof=1),
        positive=float((a>0).mean()),negative=float((a<0).mean()))

def bootstrap(task,out):
    x,t,digest=lock(task)
    base=5202600+PRIMARY.index(task)*10000+2000
    k=K[task]
    u=utility(t.y,t.s,k)
    mnames=list(dict.fromkeys(a for q in CONTRASTS for a in q))
    ref=np.array([mnames.index(v) for v,w in CONTRASTS]);alt=np.array([mnames.index(w) for v,w in CONTRASTS])
    # Independent bootstrap samples for selection and deployment. Include
    # selection and prompt uncertainty. Inner replicates use common trials.
    repeats=16; outer=128; inner=1024
    distribution=[];conditional=[];select=[];mc=[];halves=[];full=[];pbar=[]
    for g in range(repeats):
        seed=base+10*g
        rng=np.random.default_rng(seed)
        S=resample(rng,x.strata,outer);D=resample(rng,t.strata,outer)
        bank0=bank(x,k,seed+1,128)
        a=bank0.runs(192,seed+2,inner,mnames,rosters=S)[...,0]
        freq=np.stack([(a==j).mean(1) for j in range(u.shape[1])],axis=2)
        test=u[D].mean(1)
        prob=freq[:,ref]-freq[:,alt]
        score=(prob*test[:,None]).sum(-1)
        distribution.append(score);select.append(prob@u.mean(0));pbar.append(freq)
        # Estimate uncertainty in the bootstrap functional due to finite
        # simulation. Show convergence as the number of inner trials doubles.
        row=np.arange(outer)[:,None,None]
        diff=test[row,a[:,:,ref]]-test[row,a[:,:,alt]]
        np.testing.assert_allclose(diff.mean(1),score,atol=1.e-13)
        mc.append(diff.var(1,ddof=1)/inner)
        halves.append(diff[:,:inner//2].mean(1));full.append(test)
        z=bank0.runs(192,seed+3,4096,mnames)[0,:,:,0]
        assert z.shape==(4096,len(mnames))
        q=np.stack([(z==j).mean(0) for j in range(u.shape[1])],axis=1)
        conditional.append(q[ref]-q[alt])
        if g%4==0:print(task,'bootstrap',g,flush=True)
    test=np.concatenate(full);est=np.concatenate(distribution)
    delta=np.mean(conditional,0)
    cond=test@delta.T
    selection_only=np.concatenate(select)
    half=np.concatenate(halves); mc=np.concatenate(mc)
    report=dict(seed=base,task=task,k=k,plan=digest,models=x.models,outer=len(est),inner=inner,
                independent_banks=repeats,methods=mnames,contrasts={})
    for h,(a,b) in enumerate(CONTRASTS):
        report['contrasts'][a+'-'+b]=dict(point=delta[h]@u.mean(0),joint=intervals(est[:,h]),
            selection=intervals(selection_only[:,h]),conditional=intervals(cond[:,h]),
            inner_half=intervals(half[:,h]),mc_se_rms=float(np.sqrt(mc[:,h].mean())))
    # Simultaneous band over all pairwise test contrasts. Unstudentized
    # maximum absolute centered difference is range of errors on each draw.
    eps=test-u.mean(0)
    report['deployment_pair_band_95']=np.quantile(eps.max(1)-eps.min(1),.95)
    report['deployment_pair_band_three_panels']=np.quantile(eps.max(1)-eps.min(1),1-.05/3)
    np.savez_compressed(out/f'{task}_bootstrap.npz',test=test,prob=np.concatenate(pbar),contrasts=est,
                        cond=cond,inner_half=half,selection=selection_only,mc=mc)
    print(task,'joint',report['contrasts']['halveearly-halvepair']['joint'],flush=True)
    return report

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('kind',choices=('main','slot','full','bootstrap'))
    ap.add_argument('tasks',nargs='+',choices=PRIMARY)
    a=ap.parse_args()
    out=Path(os.environ['RANK_PRIVATE'])
    for task in a.tasks:
        result=bootstrap(task,out) if a.kind=='bootstrap' else point(task,a.kind)
        save(out/f'{task}_{a.kind}.json',result)

"""Prespecified primary evaluation. Never run until the three historical locks pass."""
from pathlib import Path
import json,os,sys,time
import numpy as np
from rank2.mt_inference import interval,Estimate
from rank2.identity_verify import Shared,TARGET,SEED,DRAWS,proof
from rank2.identity_data import SOURCES,LOCK,DIR,ROOT,read,sha
from rank2.identity_fit import order_digest,POLICIES
from rank2.route_inference import wald_lower,bootstrap_upper
from rank2.menu import primary,weights,components
from rank2.mt_eval import top
from rank2.decision import save

CONTRASTS=['target','H-P','O-P','O-H','F-P','mix_cost','CV-P','CV-H','T-2']
POLICY='History Pair PairOffset Full FullOffset Two Eight RRP Borda BordaOffset Zmean ZmeanOffset Zmedian Rich Bonus NoID Random'.split()
H,P,O,F=range(4)
def lower(draw,alpha):
    k=int((len(draw)+1)*alpha)
    assert 1<=k<=len(draw)
    return float(np.partition(draw,k-1)[k-1])
def info(value,sample):
    return dict(estimate=float(value),ci=interval(sample),low05=lower(sample,.05),low01=lower(sample,.01))

def field(gap,weights):
    a=[z.value for z in gap]
    se=[z.influence for z in gap]
    draw=[z.draw-z.value for z in gap]
    target=sum(w*x.min() for w,x in zip(weights,a))
    boot=sum(w*d.draw.min(1) for w,d in zip(weights,gap))
    out=dict(estimate=float(target),wins=int(sum(v.min()>1.e-10 for v in a)),losses=int(sum(v.min()< -1.e-10 for v in a)))
    for alpha in (.05,.01):
        z=wald_lower(a,se,alpha=alpha,weights=weights)
        u=bootstrap_upper(a,draw,alpha=alpha,gamma=alpha/10,weights=weights)
        out[str(alpha)]=dict(lower=lower(boot,alpha),wald=z.lower,gap=z.gap,upper=u)
    return out

def value_table(s,d,v):
    n,t=d.y.shape
    y=d.y*100
    ks=[2,4,8,t]
    assert t>8
    keys=list(s);Z=np.stack(list(s.values()),axis=2)
    stats={};at=[];share=[]
    # Small blocks avoid materializing a large four-dimensional bank.
    for i in range(0,len(keys),8):
        p=weights(Z[:,:,i:i+8],ks)
        x,q,z=components(p,y,v,np.zeros(n,dtype=int))
        at.append(x);share.append(q)
        for k,a in z.items():stats.setdefault(k,[]).append(a)
    values=np.concatenate(at,axis=1)
    w=top(Z)
    assert np.max(abs(values[:,:,-1]-np.einsum('ntj,nt->nj',w,y)))<1.e-9
    z={k:np.vstack(a) for k,a in stats.items()}
    assert np.max(abs(z['signal'][0]))<1.e-9 and keys[0]=='History'
    return keys,values,w,np.vstack(share),z

def expected_counts(u,y,v,h):
    # Comparison to a deterministic incumbent, uniform ties for the alternative.
    diff=y-y[:,h,None]
    def total(z):return np.einsum('n,ntj,nt->j',v,u,z)
    pos=total(diff>0);neg=total(diff<0)
    change=1-v@u[:,h]
    gain=total(np.maximum(0,diff));loss=total(np.maximum(0,-diff))
    assert np.min(change-pos-neg)>-1.e-9
    return np.column_stack([change,pos,neg,gain,loss])

def panel(a,b,z,base):
    assert z['history']==a.desc() and b.y is not None
    assert dict(b.desc(),labels=None)==z['future']
    assert a.systems==z['systems'] and a.judges==z['judges']
    s,slopes=primary(a.scores,a.y,b.scores,a.w,z['choices'])
    assert {k:order_digest(x) for k,x in s.items()}==z['orders']
    assert np.max(abs(np.array(slopes)-z['slopes']))<1.e-9
    y=b.y*100;v=b.w
    s.update(Hindsight=y,BestMean=np.broadcast_to(v@y,y.shape))
    keys,x,w,q,g=value_table(s,b,v)
    h=z['system']
    assert np.max(abs(x[:,0,-1]-y[:,h]))<1.e-9
    assert np.max(abs(g['grade']-np.einsum('n,njk->jk',v,x)))<1.e-9
    pids=[keys.index(k) for k in POLICY]
    assert POLICY[:4]==POLICIES
    raw=[keys.index('Raw'+str(i)) for i in range(len(b.judges))]
    spec=base.view(b,v)
    # The same group multiplier changes both sides of the counterfactual shuffle.
    Q=spec.reduce(w[:,:,pids[P]])
    U=spec.reduce(y)
    mix=Q.value@U.value
    draws=np.einsum('bt,bt->b',Q.draw,U.draw)
    assert abs(mix-g['mix'][pids[P],-1])<1.e-9
    Vs=spec.reduce(x[:,pids,-1])
    pair2=spec.reduce(x[:,pids[H],0]-x[:,pids[P],0])
    optimum=spec.reduce(x[:,pids[H],-1,None]-x[:,raw,-1])
    assert np.allclose(optimum.value,Vs.value[H]-g['grade'][raw,-1])
    def effects(scores,control,two):
        h,p,o,f=[scores[...,j] for j in [H,P,O,F]]
        deployed=h if z['forecast']['deploy']=='History' else p
        return np.stack([p-control,h-p,o-p,o-h,f-p,h-control,deployed-p,deployed-h,h-p-two],axis=-1)
    main=effects(Vs.value,mix,pair2.value)
    boot=effects(Vs.draw,draws,pair2.draw)
    assert abs(main[0]+main[1]-main[5])<1.e-10 and abs(boot[:,0]+boot[:,1]-boot[:,5]).max()<1.e-9
    cnt=expected_counts(w,y,v,h)
    assert np.max(abs(cnt[:,3]-cnt[:,4]-g['grade'][:,-1]+g['grade'][0,-1]))<1.e-9
    policy=Vs.value
    forecast=z['forecast']['gaps']
    err={k:(np.array(u)-main[[1,2]]) for k,u in forecast.items()}
    out=dict(task=b.task,assessment=b.desc(),rules=keys,ks=[2,4,8,len(b.systems)],
        widths={k:t.tolist() for k,t in g.items()},shares=q[:,-1].tolist(),counts=cnt.tolist(),
        counts_labels=['change','strict_improvement','strict_loss','gain_points','loss_points'],
        policy_ci=interval(Vs.draw),effects={k:info(m,boot[:,i]) for i,(k,m) in enumerate(zip(CONTRASTS,main))},
        best_raw=b.judges[int(np.argmin(optimum.value))],history_vs_raw=optimum.value.tolist(),
        forecast_error={k:t.tolist() for k,t in err.items()})
    return dict(report=out,effects=main,boot=boot,policy=policy,policy_boot=Vs.draw,
        forecast=forecast,raw=optimum,counts=cnt[pids],task=a.task,
        width=g['grade'][pids],widthsignal=g['signal'][pids])

def strata(parts):
    # Explicitly list each target. Summaries use the same panel weights as
    # the main target, renormalized to the retained panels.
    z={}
    all_weights={'w26':1/12,'oeg':1/60,'xlsum':1/84,'livecodebench':1/6,'mmlupro':1/6}
    for key,tasks in [('main',set(all_weights)),('w26',{'w26'}),('mist',{'oeg','xlsum'}),
                     ('oeg',{'oeg'}),('xlsum',{'xlsum'}),('rbench',{'livecodebench','mmlupro'}),
                     ('livecodebench',{'livecodebench'}),('mmlupro',{'mmlupro'})]:
        z[key]={name:all_weights[u['task']] for name,u in parts.items() if u['task'] in tasks}
    assert abs(sum(z['main'].values())-1)<1.e-12 and len(z['main'])==30
    return z

def combine(parts,amount):
    items=[parts[k] for k in amount]
    w=np.array(list(amount.values()),dtype=float);w/=sum(w)
    def avg(key):
        return sum(p*u[key] for p,u in zip(w,items))
    e=avg('effects');d=avg('boot')
    outcomes=np.stack([x['effects'] for x in items])
    score=avg('policy');policy_draws=avg('policy_boot')
    a=field([u['raw'] for u in items],w)
    shortfall=np.array([x['raw'].value.min() for x in items])
    report=dict(n=len(w),weights=dict(zip(amount,w.tolist())),history_vs_best=a,
        scores={k:info(score[i],policy_draws[:,i]) for i,k in enumerate(POLICY)},
        expected_counts=avg('counts').tolist(),widths=avg('width').tolist(),targeting=avg('widthsignal').tolist(),
        effects={},predictions={})
    if len(items)>1:
        leave=(a['estimate']-shortfall*w)/(1-w)
        a['delete']=[float(leave.min()),float(leave.max())]
    for j,k in enumerate(CONTRASTS):
        vals=outcomes[:,j]
        x=info(e[j],d[:,j])
        if len(w)>1:
            leave=(e[j]-w*vals)/(1-w)
            x['delete']=[float(leave.min()),float(leave.max())]
        x.update(wins=int((vals>1.e-9).sum()),losses=int((vals< -1.e-9).sum()))
        report['effects'][k]=x
    for key in items[0]['forecast']:
        pred=np.array([u['forecast'][key] for u in items])
        truth=outcomes[:,[1,2]]
        delta=pred-truth
        regret=np.maximum(truth,0)-truth*(pred>0)
        report['predictions'][key]=dict(mean=(w@pred).tolist(),bias=(w@delta).tolist(),
            absolute=(w@abs(delta)).tolist(),regret=(w@regret).tolist(),
            correct=((truth*pred>0)&(abs(truth)>1.e-9)).sum(0).tolist(),
            active=(abs(truth)>1.e-9).sum(0).tolist())
    return report

def collect():
    base=Shared()
    summaries={}
    for src in SOURCES:
        r=json.loads(LOCK[src].read_text())['panels']
        for key,(a,b) in sorted(read(src,True).items()):
            summaries[key]=panel(a,b,r[key],base)
            print('evaluated',key,flush=True)
    return summaries

def main():
    proof()
    parts=collect()
    amt=strata(parts)
    output={k:combine(parts,m) for k,m in amt.items()}
    overall=output['main']['effects']
    success=all(overall[k]['low05']>0 for k in CONTRASTS[:3])
    delete={}
    for src in SOURCES:
        m={k:v for k,v in amt['main'].items() if k.split('/')[0]!=src}
        d=combine(parts,m)
        delete[src]=dict(effects=d['effects'],history_vs_best=d['history_vs_best'])
    z=dict(job=os.environ['SLURM_JOB_ID'],draws=DRAWS,seed=SEED,proof=sha(TARGET),policies=POLICY,
        contrasts=CONTRASTS,success=bool(success),summary=output,delete=delete,
        panels={k:u['report'] for k,u in parts.items()},
        code={x:sha(ROOT/'rank2'/x) for x in ['identity_assess.py','route_inference.py','mt_inference.py']})
    save(Path(os.environ['RANK_PRIVATE'])/'identity_assess.json',z)
    print('PASS',len(parts),success)
if __name__=='__main__':main()

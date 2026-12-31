"""AUC, sampling composition and higher-order agreement on alternate generators.

All inferences here are exploratory. Include the contrasts used to notice a reversal.
"""
from pathlib import Path
import json,sys,os
from itertools import combinations
import numpy as np
from rank2.trajectory import exact
from rank2.utility import utility,auc,mix
from rank2.generator_test import source,read,masks,TASKS,sha,LOCK,save,BASE
from rank2.panel import Panel

def outcomes(y,s):
    q=auc(y,s)
    u2=utility(y,s,2);u8=utility(y,s,8);ut=utility(y,s,y.shape[1])
    mask=np.isfinite(q[:,0])
    assert np.all(np.isfinite(q)==mask[:,None]) and mask.any()
    a=np.column_stack([np.nanmean(q,0),u2.mean(0),u8.mean(0),ut.mean(0)])
    return dict(n=len(y),mixed=int(mask.sum()),accuracy=a.tolist(),gap=(a[0]-a[1]).tolist())

def tie_break(x):
    rows={}
    s=x.s;y=x.y
    n,t,j=s.shape
    for name,ix in [('earliest',np.arange(t)),('latest',np.arange(t-1,-1,-1))]:
        ranking=ix[np.argsort(-s[:,ix,:],axis=1,kind='stable')]
        strict=np.empty_like(ranking)
        np.put_along_axis(strict,ranking,np.arange(t,0,-1)[None,:,None],axis=1)
        rows[name]=outcomes(y,strict)
    raw=outcomes(y,s)
    group=s==s.max(1,keepdims=True)
    good=(group&y[:,:,None].astype(bool)).any(1)
    bad=(group&~y[:,:,None].astype(bool)).any(1)
    return dict(**rows,integrated=raw,top_cross_ties=(good&bad).sum(0).tolist(),
        tie_worst_lead=float((~bad[:,0]).mean()-good[:,1].mean()))

def details(x):
    pos=x.y.sum(1).astype(int);t=x.y.shape[1];keep=(pos>0)&(pos<t)
    q=auc(x.y,x.s)[keep]
    a=q[:,0]-q[:,1]
    out={}
    for k in [2,4,8,16,t]:
        p=mix(x.y,k)[keep];v=utility(x.y,x.s,k)[keep]
        # Conditional on seeing both labels on the deployment slate.
        c=(v[:,0]-v[:,1])/p
        assert max(abs(c))<=1.+1.e-12
        if k==2:np.testing.assert_allclose(c,a,rtol=0,atol=3e-14)
        # Both paths to the target, then their average allocation.
        wt_a=p@a/sum(p); wt_c=p@c/sum(p)
        reweight=.5*(wt_a-a.mean()+wt_c-c.mean())
        within=.5*(c.mean()-a.mean()+wt_c-wt_a)
        mass=p.sum()/len(pos)
        assert abs(mass*(a.mean()+reweight+within)-(v[:,0]-v[:,1]).sum()/len(pos))<1e-12
        out[k]=dict(equal_pair=a.mean(),mixed_weighted_pair=wt_a,uniform_conditional=c.mean(),mixed_conditional=wt_c,
            reweight=reweight,within=within,prob_mixed=mass,full=mass*wt_c)
    bins=[(1,1),(2,3),(4,6),(7,15),(16,25),(26,30),(31,31)]
    strata={f'{l}_{h}':outcomes(x.y[sel],x.s[sel]) for l,h in bins if (sel:=(pos>=l)&(pos<=h)).any()}
    assert sum(r['n'] for r in strata.values())==len(q)
    return dict(composition=out,pass_groups=strata)

def bootstrap(x,seed,reps=8192):
    n,t,j=x.s.shape
    prof,_,_,_,_,w=exact(x.y,x.s)
    u=prof@w
    q=auc(x.y,x.s)
    keep=np.isfinite(q[:,0])
    mean_q=q[keep].mean(0)
    mean=u.mean(0)
    pair_q=mean_q[0]-mean_q[1]
    pair_u=mean[0]-mean[1]
    rng=np.random.default_rng(seed)
    a=[];b=[];q_sup=[];combined=[]
    q_freq=np.zeros(j);u_freq=np.zeros(j);paired_loss=[]
    for h in range(reps//128):
        cnt=rng.multinomial(n,np.full(n,1/n),128)
        y=(cnt@u.reshape(n,-1)/n).reshape(128,j,t)
        z=cnt[:,keep]@q[keep]/cnt[:,keep].sum(1)[:,None]
        a.extend(z[:,0]-z[:,1])
        b.extend(y[:,0,:]-y[:,1,:])
        e=np.ptp(z-mean_q,axis=1)
        q_sup.extend(e)
        combined.extend(np.maximum(e,np.ptp(y-mean,axis=1).max(1)))
        # Descriptive re-selection on resampled pools, in-sample winner's bias.
        def f(v):
            best=v>=v.max(1,keepdims=True)-1e-12
            return best/best.sum(1,keepdims=True)
        prior=f(z);q_freq+=prior.sum(0);u_freq+=f(y[:,:,-1]).sum(0)
        paired_loss.extend(y[:,:,-1].max(1)-(prior*y[:,:,-1]).sum(1))
    a=np.array(a);b=np.array(b)
    def interval(v):
        return dict(mean=float(np.mean(v)),sd=float(np.std(v,ddof=1)),ci95=np.quantile(v,[.025,.975]).tolist(),
            ci9875=np.quantile(v,[.00625,.99375]).tolist())
    def sup(d):
        return dict(p95=np.quantile(d,.95),p9875=np.quantile(d,.9875))
    sel=np.maximum(abs(a-pair_q),abs(b-pair_u).max(1))
    return dict(seed=seed,reps=reps,observed=outcomes(x.y,x.s),auc=interval(a),f2=interval(b[:,1]),f8=interval(b[:,7]),
       ft=interval(b[:,-1]),q_simultaneous=sup(q_sup),all_simultaneous=sup(combined),one_pair_simultaneous=sup(sel),
       higher_order_amplification=interval(b[:,-1]-b[:,1]),auc_to_f32=interval(b[:,-1]-a),
       opposite=float(((a<0)&(b[:,-1]>0)).mean()),boot_auc=(q_freq/reps).tolist(),boot_winner=(u_freq/reps).tolist(),
       in_sample_boot_loss=interval(paired_loss))

def run(task,base):
    name=task
    a=read(name,base)
    p=BASE/base['job']/f'{name}.npz'
    with np.load(p,allow_pickle=False) as f:
        z=dict(f);z['models']=tuple(z['models'].tolist())
        raw=Panel(**z)
    assert raw.fingerprint()==base['panels'][name]['meta']['sha256']
    assert raw.cached().fingerprint()==a.fingerprint()
    roles={}
    for i,(role,m) in enumerate(masks(task,a)):
        x=a.subset(m)
        rec=dict(first=outcomes(x.y,x.s),raw=outcomes(x.y,raw.s[m]))
        if role==('all' if task.startswith('h') else 'deployment'):
            rec.update(bootstrap=bootstrap(x,17310000+10000*list(TASKS).index(task)),
                       tie=tie_break(x),**details(x))
            # Repeat the conditional rule keeping the last score per text instead.
            last=np.take_along_axis(raw.s[m],np.argmax((x.same[:,:,None]==x.same[:,None, :])*
                   np.arange(1,33)[None,None,:],axis=2)[:,:,None],axis=1)
            rec['last']=outcomes(x.y,last)
            no_rep=(x.same==np.arange(x.y.shape[1])).all(1)
            if no_rep.any() and np.any(np.ptp(x.y[no_rep],axis=1)):
                rec['distinct']=outcomes(x.y[no_rep],x.s[no_rep])
            print(task,rec['first']['gap'],rec['bootstrap']['auc'],rec['bootstrap']['all_simultaneous'],flush=True)
        roles[role]=rec
    return dict(name=name,job=os.environ['SLURM_JOB_ID'],code=sha(Path(__file__)),lock=sha(LOCK),roles=roles,
            models=a.models,columns=['auc','F2','F8','F32'])

if __name__=='__main__':
    base,_=source()
    for task in sys.argv[1:]:
        save(Path(os.environ['RANK_PRIVATE'])/(task+'_auc_gap.json'),run(task,base))

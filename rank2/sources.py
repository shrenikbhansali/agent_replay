"""Decompose switch and grade risk by sharing nested sources of randomness."""
import os,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from rank2.decision import K,PRIMARY,save
from rank2.tournament import lock
from rank2.utility import paired

def experiments(x,rb,rng,draws,n,mode):
    q,t=x.y.shape
    j=len(x.models)
    def uniforms():
        u=rng.random((draws,q))
        return np.argpartition(u,n-1,axis=1)[:,:n]
    def priority():return rng.random((draws,j))
    def file(ids):
        h=x.y[ids].astype(bool)
        r=rng.random(h.shape)
        cap=1 if mode=='one' or rb else 5
        m=np.minimum(cap,np.minimum(h.sum(2),t-h.sum(2))).astype(int)
        assert np.all(m>0)
        # Independent uniform index orders in each class. Choice of irrelevant
        # padding indices has no effect. Across rows use equal question weight.
        pos=np.argsort(np.where(h,r,2.),axis=2)[:,:,:cap]
        neg=np.argsort(np.where(~h,r,2.),axis=2)[:,:,:cap]
        use=np.arange(cap)<m[:,:,None]
        vals=x.s[ids[:,:,None],pos]
        opp=x.s[ids[:,:,None],neg]
        # Integer scale gives exact ties for averages over one through five pairs.
        def points(other):
            arr=np.sign(vals-other).astype(np.int32)
            return (arr*(60//m[:,:,None]*use)[:,:,:,None]).sum((1,2))
        matched=points(opp)
        if cap==1:return matched,matched,matched
        perm=np.argsort(np.where(use,rng.random(use.shape),2.),2)
        shuffled=points(np.take_along_axis(opp,perm[:,:,:,None],2))
        # Scale 60^2 is divisible by all squared denominators.
        cross=np.zeros_like(matched)
        for f in range(cap):
            diff=np.sign(vals-opp[:,:,f:f+1]).astype(np.int32)
            cross+=(diff*(3600//(m*m)[:,:,None]*use*use[:,:,f:f+1])[:,:,:,None]).sum((1,2))
        return matched,shuffled,cross
    ids=uniforms()
    v,w,average=file(ids)
    fresh,_,other_mean=file(ids)
    total,_,total_mean=file(uniforms())
    p=priority();z=priority()
    def top(a,r):return np.where(a==a.max(1,keepdims=True),r,-1.).argmax(1)
    return dict(orig=top(v,p),independent=top(total,z),same_priority=top(total,p),
        same_prompts=top(fresh,p),same_endpoints=top(w,p),
        shared_q_only=top(fresh,z),shared_q_e=top(w,z),priority_only=top(v,z),
        cross=top(average,p),cross_fresh=top(other_mean,p),cross_all=top(total_mean,z))

def run(task,mode,reps=16,trials=1024):
    seed=6202600+PRIMARY.index(task)*10000+int(mode=='one')*1000
    X,test,dig=lock(task)
    rb=task=='rb'
    eligible=1 if rb or mode=='one' else 2
    pos=X.y.sum(1)
    mask=(pos>=eligible)&(pos<=X.y.shape[1]-eligible)
    x=X.subset(mask)
    n=min(96,len(x.y))
    u,d=paired(test.y,test.s,K[task]);u=u.mean(0);d=d.mean(0)
    def risk(a,b):return np.stack([a!=b,d[a,b],np.square(u[a]-u[b])],1).mean(0)
    data=defaultdict(list)
    for z in range(reps):
        rng=np.random.default_rng(seed+z)
        batch=64
        blocks=[experiments(x,rb,rng,batch,n,mode) for _ in range(trials//batch)]
        a={k:np.concatenate([block[k] for block in blocks]) for k in blocks[0]}
        effects={k:risk(a['orig'],a[k]) for k in a if k not in ['orig','cross_fresh','cross_all']}
        effects.update(cross_full=risk(a['cross'],a['cross_all']),
                       cross_after_q=risk(a['cross'],a['cross_fresh']))
        paths={'priority_first':['independent','same_priority','same_prompts','same_endpoints'],
               'priority_last':['independent','shared_q_only','shared_q_e','priority_only']}
        for path,keys in paths.items():
            increments=-np.diff(np.stack([effects[k] for k in keys]+[np.zeros(3)]),axis=0)
            np.testing.assert_allclose(increments.sum(0),effects['independent'],atol=1e-10)
            labels=['priority','prompt','endpoint','matching'] if path=='priority_first' else ['prompt','endpoint','matching','priority']
            for lbl,v in zip(labels,increments):data[path+'_'+lbl].append(v)
        for k,v in effects.items():data[k].append(v)
        data['accuracy'].append([u[a[k]].mean() for k in ('orig','cross')])
        data['averaging_gain'].append([np.mean(u[a['cross']]-u[a['orig']])])
    out=dict(seed=seed,task=task,mode=mode,pool=len(x.y),sample=n,matching_supported=not rb and mode!='one',
             reps=reps,trials=trials,plan=dig,risk_axes=['switch','different_grade','squared_accuracy_difference'],
             accuracy_axes=['matched','crossed'],estimates={})
    for k,arr in data.items():
        r=np.array(arr)
        out['estimates'][k]=dict(mean=r.mean(0).tolist(),mcse=(r.std(0,ddof=1)/np.sqrt(len(r))).tolist())
    print(task,mode,len(x.y),n,[(key,round(100*row['mean'][0],3))
        for key,row in out['estimates'].items() if key.startswith('priority_first') or key in ('independent','cross_full','averaging_gain')],flush=True)
    return out

if __name__=='__main__':
    for task in sys.argv[1:]:
        rows={}
        for mode in (('one',) if task=='rb' else ('one','multi')):
            rows[mode]=run(task,mode)
        save(Path(os.environ['RANK_PRIVATE'])/f'{task}_sources.json',rows)

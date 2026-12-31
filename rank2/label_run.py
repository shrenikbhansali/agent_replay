"""Grade-query study. Checkpoints are written per panel under a private job directory."""
import json,sys,os,time
from pathlib import Path
import numpy as np
from rank2.mt_data import ROOT,sha,SEL,samples
from rank2.mt_eval import group_weights,choose,utility
from rank2.label_design import cap,draw,lib,selection,rows,make,bernoulli,radii
from rank2.label_cost import stream,SEED,TRIALS,support,freq
from rank2.incoming import percentile
from rank2.decision import save

PLAN=ROOT/'prereg/rank2_mt_labels.md'
LOCK=ROOT/'prereg/rank2_mt_label_choices.json'
PCT=[5,10,25,50]
ARMS='Uniform Norm Sum Envelope Focus Absolute Variance Range Segment Weighted Bernoulli'.split()
FILES=['pivotal.cpp','label_design.py','label_run.py','label_cost.py','mt_eval.py','mt_data.py','incoming.py']

def stamps():
    return dict(code={k:sha(ROOT/'rank2'/k) for k in FILES},plan=sha(PLAN),decisions=sha(SEL),
        seed=SEED,trials=TRIALS,arms=ARMS,fractions=PCT)

def get_draws(P,w,b,pct,key,part,trials):
    n=len(w);t=P.shape[2]//n;size=b//t
    plans=make(P,b)
    plans.update(Segment=(np.full(n,size/n),{}),Weighted=(cap(w,size),{}))
    assert set(plans)==set(ARMS)-{'Bernoulli'}
    for name,(p,info) in plans.items():
        z=draw(p,trials,stream(key,part,pct,name))
        if name in ('Segment','Weighted'):
            p=p.repeat(t)
            z=z.repeat(t,axis=1)
        yield name,p,z,info
    p=bernoulli(plans['Envelope'][0],b)
    s=stream(key,part,pct,'Bernoulli')
    z=np.random.default_rng(s).random((trials,len(p)))<p
    fall=z.sum(1)>b
    if fall.any():
        z[fall]=draw(np.full(len(p),b/len(p)),int(fall.sum()),stream(key,part,pct,'fallback'))
    yield 'Bernoulli',p,z,dict(overflow=int(fall.sum()),fall=fall,expected=float(p.sum()))

def differences(U):
    """U: trial x budget x judge. Return trial x contrast in rows(P) order."""
    i,j=np.triu_indices(U.shape[2],1)
    return (U[:,:,i]-U[:,:,j]).reshape(len(U),-1)

def stats(U,true):
    """One row per trial. All values here are fractions of the ESA scale."""
    d=U-true
    error=np.max(np.ptp(d,axis=2),axis=1)
    arm=choose(U)
    regret=true.max(1)-true[np.arange(len(true))[None],arm]
    assert np.allclose(error,abs(differences(d)).max(1))
    return dict(error=float(error.mean()),sd=float(error.std(ddof=1)),
        rmse=float(np.sqrt(np.mean(differences(d)**2,axis=0).max())),
        regret=float(regret.max(1).mean()),last=float(regret[:,-1].mean()),counts=freq(U[:,-1])),error

def intervals(A,p,z,y,U,true,block=1):
    # For a whole segment use a_i=sum |a_slot| with within-segment normalized
    # signed grade in [-.5,.5]. Each segment is one pivotal variable.
    if block>1:
        a=abs(A).reshape(len(A),-1,block).sum(2)
        r,V=radii(a,p[::block])
    else:r,V=radii(A,p)
    # Deterministic completion interval intercept and half-width.
    intercept=(z*(y-.5))@A.T
    width=.5*((1.-z)@abs(A).T)
    truth=differences(true[None])[0]
    assert np.all(abs(intercept-truth)<=width+2.e-11)
    estimate=differences(U)
    low=np.maximum(estimate-r,intercept-width)
    high=np.minimum(estimate+r,intercept+width)
    cov=(abs(estimate-truth)<=r+2.e-11).all(1)
    joint=((low<=truth+2.e-11)&(truth<=high+2.e-11)).all(1)
    assert np.array_equal(cov,joint)
    empty=(low>high+2.e-11).any(1)
    span=(high-low).clip(min=0.)
    return dict(coverage=float(cov.mean()),both=float(joint.mean()),empty=int(empty.sum()),
        maxWidth=float(2*r.max()),meanWidth=float(2*r.mean()),maxBoth=float(span.max(1).mean()),
        meanBoth=float(span.mean()),maxCompletion=float(2*width.max(1).mean()),
        meanCompletion=float(2*width.mean()),variance=float(V.max()))

def simulate(P,w,y,proxy,pct,key,part,trials):
    n=len(w);t,j,m=P.shape
    assert m==(t+1)*n and len(proxy)==len(y)==m
    b=(pct*n//100)*(t+1)
    assert 8<=b<=m
    true=P@y;A=rows(P)
    M=P.reshape(-1,m).T
    def points(values):
        return (values@M).reshape(-1,t,j)
    out={};bank={}
    for name,p,z,info in get_draws(P,w,b,pct,key,part,trials):
        cost=z.sum(1)
        assert np.all(cost<=b) and np.max(abs(A[:,p==0]),initial=0)==0
        inv=np.divide(1.,p,out=np.zeros(m),where=p>0)
        obs=z*inv
        if name=='Bernoulli':
            fall=info.pop('fall')
            obs[fall]=z[fall]*(m/b)
        U=points(obs*(y-.5))+.5
        X=points(obs*(y-proxy))+P@proxy
        center,bank[name]=stats(U,true)
        corrected,bank[name+'Proxy']=stats(X,true)
        row=dict(center=center,proxy=corrected,cap=b,mean=float(cost.mean()),min=int(cost.min()),max=int(cost.max()),solver=info)
        if name!='Bernoulli':
            block=t+1 if name in ('Segment','Weighted') else 1
            row['bands']=intervals(A,p,z,y,U,true,block)
            if 'upper' in info:assert abs(row['bands']['variance']-info['upper'])<1.e-10
        out[name]=row
    return out,bank

def one(d):
    start=time.monotonic()
    n,t,j=d.scores.shape
    name=d.key.replace('/','_')
    path=Path(os.environ['RANK_PRIVATE'])
    w=group_weights(d.groups);P=selection(d.scores,w)
    proxy=percentile(d.scores).mean(2).ravel()
    y=d.grade().ravel()/100
    assert 0<=y.min()<=y.max()<=1
    F=utility(d.scores,d.grade())
    assert np.max(abs(P@y-np.einsum('n,nkj->kj',w,F[:,1:])/100))<1.e-11
    out={};bank={}
    for pct in PCT:
        res,v=simulate(P,w,y,proxy,pct,d.key,d.part,TRIALS)
        out[pct]=res
        for k,a in v.items():bank[str(pct)+'_'+k]=a
        print(d.key,pct,'elapsed',round(time.monotonic()-start,2),flush=True)
    np.savez(path/(name+'.npz'),**bank)
    a=rows(P)
    record=dict(key=d.key,year=d.year,lp=d.lp,part=d.part,hash=d.fingerprint(),n=n,t=t,j=j,
        raters=len(d.humans),exposure=float(np.max(abs(a),0).sum()),slots=int(np.sum(np.max(abs(a),0)>0)),
        runs=out,bank=sha(path/(name+'.npz')),equal=support(d) if d.part=='select' else None)
    save(path/(name+'.json'),record)
    return name,sha(path/(name+'.json'))

def main(part):
    from rank2.mt_lock import verify
    from multiprocessing import get_context
    assert part in ['select','assess'] and __debug__
    if part=='assess':
        from rank2.label_lock import checked
        checked()
    verify()
    lib()
    data=[d for d in samples(part) if d.unit=='esa']
    assert len(data)==23
    data.sort(key=lambda d:d.scores.size*len(d.systems)*len(d.models),reverse=True)
    start=stamps()
    with get_context('fork').Pool(int(os.environ.get('SLURM_CPUS_PER_TASK','1'))) as pool:
        finished=dict(pool.imap_unordered(one,data))
    assert len(finished)==23 and start==stamps()
    save(Path(os.environ['RANK_PRIVATE'])/'labels.json',dict(part=part,job=os.environ['SLURM_JOB_ID'],completed=finished,**start))
    print('PASS',part,len(finished))

if __name__=='__main__':main(*sys.argv[1:])

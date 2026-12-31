"""Honest correction from independent pivotal draws on disjoint folds of slots."""
import hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from rank2.label_design import draw,lib,make,cap,rows,selection
from rank2.label_run import stats,PCT,TRIALS
from rank2.label_lock import checked
from rank2.incoming import percentile
from rank2.mt_eval import group_weights
from rank2.mt_data import samples,ROOT,sha,SEL
from rank2.decision import save

SEED=2026123105
PLAN=ROOT/'prereg/rank2_mt_cross.md'
LOCK=ROOT/'prereg/rank2_mt_cross_choices.json'
ARMS='Segment Weighted ClusterNorm Norm Envelope Uniform Range'.split()
MODES='center mean regression naive'.split()
def stream(*keys):
    return int.from_bytes(hashlib.sha256(repr((SEED,)+keys).encode('utf-8')).digest()[:8],'big')

def stamps():
    paths=['label_cross.py','label_run.py','pivotal.cpp','label_design.py','mt_eval.py','incoming.py']
    return dict(code={k:sha(ROOT/'rank2'/k) for k in paths},plan=sha(PLAN),seed=SEED,trials=TRIALS,
        fractions=PCT,arms=ARMS,modes=MODES,decisions=sha(SEL))

def split(w,key,part):
    seed=stream(key,part,'partition')
    mix=np.random.default_rng(seed).permutation(len(w))
    idx=mix[np.argsort(-w[mix],kind='stable')]
    return idx[::2],idx[1::2]

def features(s):
    n,t,j=s.shape
    a=percentile(s).reshape(n*t,j)
    b=(rankdata(s.reshape(n*t,j),axis=0,method='average')-1)/(n*t-1)
    return np.column_stack([np.ones(n*t),np.tile(np.eye(t),(n,1)),a,b,a*a,b*b,
                            ((1-a)*(t-1)<(t/6)-1.e-9),s.reshape(n*t,j)==np.repeat(s.max(1),t,axis=0)])

def predict(source,target,z,y):
    # No labels enter the fit except those corresponding to actual query IDs.
    size=int(z[0].sum())
    assert size>0 and np.all(z.sum(1)==size)
    idx=np.nonzero(z)[1].reshape(len(z),size)
    means=y[idx].mean(1)
    d=source.shape[1];ridge=4.*np.eye(d)
    pred=np.empty((len(z),len(target)))
    for i,row in enumerate(idx):
        X=source[row]
        beta=np.linalg.solve(X.T@X+ridge,X.T@(y[row]-.5))
        pred[i]=target@beta
    return means,np.clip(pred+.5,0.,1.)

def plans(P,w,num,t):
    z=make(P,num*t,requested={'Range'})
    q={k:z[k] for k in ('Uniform','Norm','Envelope','Range')}
    C=np.linalg.norm(rows(P).reshape(-1,len(w),t),axis=(0,2))
    for name,g in [('Weighted',w),('Segment',np.ones(len(w))),('ClusterNorm',C)]:
        q[name]=cap(g,num),{}
    return q

def simulations(y,X,w,t,P,folds,num,tag,trials):
    idx=[(v[:,None]*t+np.arange(t)[None]).ravel() for v in folds]
    M=P.reshape(-1,len(y)).T
    parts=[plans(P[:,:,i],w[v],u,t) for v,i,u in zip(folds,idx,[(num+1)//2,num//2])]
    assert min(num//2,len(folds[1])-num//2)>0
    true=P@y
    result={};bank={}
    for arm in ARMS:
        data=[]
        for r,(p,info) in enumerate(q[arm] for q in parts):
            z=draw(p,trials,stream(*tag,arm,r))
            if arm in ('Weighted','Segment','ClusterNorm'):
                z,p=z.repeat(t,axis=1),p.repeat(t)
            assert z.shape==(trials,len(idx[r]))
            data.append((p,z,info))
        estimate={m:np.zeros((trials,M.shape[1])) for m in MODES}
        used=[];solvers=[]
        for r in (0,1):
            i,h=idx[r],idx[1-r]
            p,z,solver=data[r]
            used.append(int(z[0].sum()))
            if solver:solvers.append(solver)
            assert np.max(np.ptp(P[:,:,i[p==0]],axis=1),initial=0)<1.e-15
            m,q=predict(X[h],X[i],data[1-r][1],y[h])
            weights=z*np.divide(1.,p,out=np.zeros_like(p),where=p>0)
            B=M[i]
            base=(weights*y[i])@B
            correction=B.sum(0)-weights@B
            estimate['center']+=base+.5*correction
            estimate['mean']+=base+m[:,None]*correction
            estimate['regression']+=base+((1.-weights)*q)@B
            estimate['naive']+=q@B
        item=dict(cap=num*t,used=used,solvers=solvers)
        assert sum(used)<=num*t
        for mode,V in estimate.items():
            item[mode],bank[arm+'_'+mode]=stats(V.reshape(trials,*true.shape),true)
        result[arm]=item
    return result,bank

def one(d):
    start=time.monotonic()
    n,t,j=d.scores.shape;w=group_weights(d.groups)
    f=Path(os.environ['RANK_PRIVATE']);name=d.key.replace('/','_')
    folds=split(w,d.key,d.part)
    P=selection(d.scores,w);X=features(d.scores);y=d.grade().ravel()/100.
    runs={};bank={}
    for pct in PCT:
        runs[pct],errors=simulations(y,X,w,t,P,folds,n*pct//100,(d.key,d.part,pct),TRIALS)
        for k,v in errors.items():bank[str(pct)+'_'+k]=v
        print(d.key,pct,'elapsed',round(time.monotonic()-start,2),flush=True)
    np.savez(f/(name+'.npz'),**bank)
    record=dict(key=d.key,year=d.year,part=d.part,n=n,t=t,j=j,raters=len(d.humans),hash=d.fingerprint(),
        bank=sha(f/(name+'.npz')),runs=runs)
    save(f/(name+'.json'),record)
    return name,sha(f/(name+'.json'))

def main(part):
    from multiprocessing import get_context
    assert part in ('select','assess') and __debug__
    if part=='assess':
        from rank2.cross_lock import validate
        validate()
    else:checked()
    lib();start=stamps()
    d=[x for x in samples(part) if x.unit=='esa']
    assert len(d)==23
    d.sort(key=lambda x:x.scores.size,reverse=True)
    with get_context('fork').Pool(int(os.environ.get('SLURM_CPUS_PER_TASK','1'))) as pool:
        done=dict(pool.imap_unordered(one,d))
    assert len(done)==23 and stamps()==start
    save(Path(os.environ['RANK_PRIVATE'])/'cross.json',dict(job=os.environ['SLURM_JOB_ID'],part=part,done=done,**start))
    print('PASS',part,len(done))

if __name__=='__main__':main(*sys.argv[1:])

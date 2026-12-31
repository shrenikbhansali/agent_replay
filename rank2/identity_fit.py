"""Choose the judges on historical records and forecast without assessment grades."""
import hashlib,json,os,sys
from pathlib import Path
import numpy as np
from rank2.identity_data import PLAN_SHA,PLAN,ROOT,DIR,read,check,sha,hid
from rank2.mt_eval import Calibrator,Evaluation,choose,top
from rank2.menu import primary,offsets
from rank2.decision import save

CANDIDATES=['Pair','Full','Two','Eight','RRP']
CONTRASTS=['H-P','O-P']
POLICIES=['History','Pair','PairOffset','Full']

def votes(s):
    return top(s[:,:,None])[:,:,0]

def fit(a):
    # Utility readout on [0,1], tie calibration uses the same linear normalization.
    raw=Evaluation(a.scores,a.y)
    values,threshold=raw.fit(a.w[None,:])
    scores={key:values[key][0] for key in CANDIDATES}
    picks={k:int(choose(v)) for k,v in scores.items()}
    return picks,scores,threshold[0]

def pair(a):
    return int(choose(np.array([Calibrator(a.scores[:,:,j],a.y).optimize(a.w[None])[0][0]
                    for j in range(len(a.judges))])))

def deploy(a,b,j):
    assert a.y is not None
    hist=int(choose(a.w@a.y))
    s=b.scores[:,:,j]
    beta=offsets(a.scores[:,:,j],s,a.y,a.w)
    H=np.broadcast_to(np.eye(len(a.systems))[hist],s.shape)
    return np.stack([H,votes(s),votes(beta[0])],axis=2)

def contrasts(x):
    return np.stack((x[...,0]-x[...,1],x[...,2]-x[...,1]),axis=-1)

def fold_ids(a):
    q=sorted(set(a.groups),key=lambda u:hid('rank2-forecast-0'+u))
    count=min(len(q),5)
    assert count>=2
    folded={g:i%count for i,g in enumerate(q)}
    return np.array([folded[g] for g in a.groups])

def forecast(a,b,picks,chosen):
    assert b.y is None
    f=fold_ids(a)
    y=a.y
    cp=deploy(a,a,picks['Pair'])
    train=np.einsum('ntj,nt,n->j',cp,y,a.w)
    future=deploy(a,b,picks['Pair'])
    assert np.array_equal(chosen[:,:,:3],future)
    # Historical targeting term transported to future judge shares.
    shift=np.einsum('ntj,n->tj',future,b.w)-np.einsum('ntj,n->tj',cp,a.w)
    conditional=train+(a.w@y)@shift
    oof=np.full((len(y),3),np.nan);reps=[]
    for k in np.unique(f):
        train0=a.subset(f!=k)
        valid=a.subset(f==k)
        assert not set(train0.groups)&set(valid.groups)
        # Recompute group weights on training folds. Validation contributions keep
        # their original item weights. Never normalize by fold size a second time.
        j=pair(train0)
        probs=deploy(train0,valid,j)
        reps.append(dict(split=int(k),judge=j,system=int(choose(train0.w@train0.y)),n=int((f==k).sum())))
        oof[f==k]=np.einsum('ntj,nt->nj',probs,valid.y)
    assert np.isfinite(oof).all()
    forecasts={'CV':a.w@oof,'Training':train,'Half':train*.5,'Zero':np.zeros(3),'Shares':conditional}
    return dict(folds=reps,contrasts=CONTRASTS,gaps={k:(contrasts(v)*100).tolist() for k,v in forecasts.items()},
        deploy='History' if contrasts(forecasts['CV'])[0]>0 else 'Pair')

def order_digest(x):
    # Ordered score classes encode ties as well as the frozen priority for any width.
    order=np.argsort(-x,axis=1,kind='stable')
    sorted_scores=np.take_along_axis(x,order,axis=1)
    classes=np.cumsum(np.concatenate([np.ones_like(x[:,:1]),
             sorted_scores[:,1:]!=sorted_scores[:,:-1]],axis=1),axis=1)
    q=np.empty_like(order)
    np.put_along_axis(q,order,classes.astype(order.dtype),axis=1)
    assert q.min()==1 and q.max()<=x.shape[1]<256
    return hashlib.sha256(np.ascontiguousarray(q,dtype=np.uint8).tobytes()).hexdigest()

def decision(a,b):
    assert a.y is not None and b.y is None
    check(a,b)
    choices,grades,thr=fit(a)
    assert pair(a)==choices['Pair']
    s,beta=primary(a.scores,a.y,b.scores,a.w,choices)
    chosen=top(np.stack([s[k] for k in POLICIES],axis=2))
    h=int(choose(a.w@a.y))
    assert np.array_equal(chosen[:,:,0],np.broadcast_to(np.eye(len(a.systems))[h],b.scores.shape[:2]))
    assert np.array_equal(chosen[:,:,3],top(b.scores)[:,:,choices['Full']])
    pred=forecast(a,b,choices,chosen)
    record=dict(task=a.task,history=a.desc(),future=b.desc(),judges=a.judges,systems=a.systems,
        choices=choices,system=h,threshold=thr.tolist(),training={k:v.tolist() for k,v in grades.items()},
        means=(a.w@a.y).tolist(),slopes=beta,forecast=pred,orders={k:order_digest(x) for k,x in s.items()},
        decision=hashlib.sha256(np.ascontiguousarray(chosen,dtype='<f8').tobytes()).hexdigest())
    return record

def paths(src):
    common=['identity_fit','identity_data','menu','route','incoming','mt_eval','mt_enroll']
    extra={'w26':['w26_enroll','w26_stage'],'mist':['mist_enroll','mist_stage'],
        'rbench':['identity_rbench','rbench_enroll','rbench_stage','rbench_bank','rbench_encode','rbench_score','infer']}
    return {f'rank2/{f}.py':sha(ROOT/f'rank2/{f}.py') for f in common+extra[src]}

def manifest(src):
    files={'w26':['w26_enroll','w26_stage'],'mist':['mist_enroll'],
          'rbench':['rbench_enroll','rbench_bank','rbench_stage','rbench_primary']}
    return {f+'.json':sha(DIR/(f+'.json')) for f in files[src]}

def run(src):
    assert sha(PLAN)==PLAN_SHA and __debug__
    out={}
    pairs=read(src)
    for key,(a,b) in sorted(pairs.items()):
        out[key]=d=decision(a,b)
        print('lock',key,'n',len(a.ids),len(b.ids),d['forecast']['deploy'],flush=True)
    z=dict(source=src,plan=PLAN_SHA,sealed=True,panels=out,code=paths(src),inputs=manifest(src),
        job=os.environ['SLURM_JOB_ID'])
    save(Path(os.environ['RANK_PRIVATE'])/f'rank2_identity_{src}.json',z)
    print('PASS',src,len(out))

if __name__=='__main__':run(*sys.argv[1:])

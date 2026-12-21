"""WMT25 measurements and frozen length baseline. Text and prediction preparation precede evaluation."""
from stats_io import *
import wmt_data as wd
from wmt25_data import NAMES,PAIRS,GOLD,SPLIT
import argparse
from scipy.special import softmax,log_softmax
from scipy.optimize import minimize
from functools import lru_cache
import missed
import human
import cases
import time


def features(rows):
    raw=np.array([[len(v['source']),len(v['target']),len(v['source'].split()),len(v['target'].split())] for v in rows])
    x,y,u,v=np.log1p(raw).T
    return np.column_stack([x,y,u,v,abs(y-x),abs(v-u),(x-y)**2,(u-v)**2])


@lru_cache(None)
def train():
    x=features(wd.load_inputs('train'))
    y=wd.labels('train')['y'].sum(1)
    mu=x.mean(0);sd=x.std(0).clip(1e-10)
    t=np.column_stack([(x-mu)/sd,np.ones(len(x))])
    obs=np.eye(3)[y]
    def obj(w):
        W=w.reshape(t.shape[1],3)
        a=log_softmax(t@W,axis=1)
        reg=W.copy();reg[-1]=0.
        return -np.sum(a*obs)+.5*np.sum(reg**2),(t.T@(np.exp(a)-obs)+reg).ravel()
    res=minimize(obj,np.zeros(3*t.shape[1]),jac=True,method='L-BFGS-B',
          options=dict(ftol=1e-13,gtol=1e-8,maxiter=500))
    assert res.success,res.message
    return mu,sd,res.x.reshape(-1,3),obs.mean(0)


def levelfit(rows,mode):
    mu,sd,w,c=train()
    if mode=='rate':return np.broadcast_to(c,(len(rows),3))
    x=features(rows)
    t=np.column_stack([(x-mu)/sd,np.ones(len(x))])
    return softmax(t@w,axis=1)


def predict(split,model,seed):
    rows=wd.load_inputs(split)
    if model in ('rate','length'):
        p=levelfit(rows,model)
    else:
        if split==SPLIT:
            r,=[p.parent for p in RUNS.glob(f'esa_{model}_{seed}_*/done.json')]
            status=load(r/'done.json')
            assert digest(r/'25esa.npz')==status['sha256']
            assert status['test_max']<=1e-5
            assert digest(wd.DATA/SPLIT/'inputs.jsonl.gz')==status['digest']
        else:
            r,=[p.parent for p in RUNS.glob(f'wmt_{model}_{seed}_*/complete.json')]
            assert digest(wd.DATA/split/'inputs.jsonl.gz')==load(r/'complete.json')['evals'][split]['digest']
        with np.load(r/f'{split}.npz') as z:p=z['p'].astype(float)
    assert len(p)==len(rows) and p.shape[1]==3
    return p/p.sum(1)[:,None]


def stream(split,model,seed):
    p=predict(split,model,seed)
    if split==SPLIT:
        with np.load(GOLD) as z:y=z['y']
        assert np.array_equal(wd.labels(SPLIT)['y'].sum(1),y[:,:,0].ravel())
        p=p.reshape(-1,3,3)
        assert (p.shape[0],3,2)==y.shape
        for a,b in PAIRS:
            for j in (0,1):
                key=dict(dataset='wmt25',model=model,seed=seed,split='25esa',change=NAMES[a]+'-to-'+NAMES[b],panel=j)
                yield from missed.make(key,p[:,[a,b],:],y[:,[a,b],j].astype(int),2)
    else:
        rec=wd.load_inputs(split)
        y=wd.labels(split)['y'].sum(1)
        for old,new in wd.PAIRS[split[:2]]:
            i,j,_=wd.pair_idx(rec,old,new)
            key=dict(dataset='wmt',model=model,seed=seed,split=split,change=old+'-to-'+new,panel=0)
            yield from missed.make(key,np.stack([p[i],p[j]],1),np.stack([y[i],y[j]],1),2)


def run(command,model,seed):
    z=RES/'esa'
    z.mkdir(exist_ok=True)
    suffix=command+'_'+model+'_'+str(seed)
    rows=[];facts=[];t=time.monotonic()
    for split in ([*wd.SPLITS,SPLIT] if command=='reference' else [SPLIT]):
        for c in stream(split,model,seed):
            print(c.key,c.q,c.count,'elapsed',round(time.monotonic()-t,2))
            primary=c.key['change']==NAMES[0]+'-to-'+NAMES[1]
            if command=='constants':
                import local_real
                gl=missed.certify(c.count,c.q)
                rows.append(dict(**c.describe(),**gl))
                facts.append(local_real.cohort(c))
            elif command=='proportional':
                import fraction_real
                if primary:
                    for a in [.02,.05,.1,.25]:rows.append(fraction_real.one(c,a))
            elif command=='finite':
                import ordinal_risk
                rows.extend(ordinal_risk.run(c,4096 if primary else 1024,1024 if primary else 512))
            elif command=='reference':
                import sensitivity
                # Product working law on severe bit. Budget per individual regression target.
                if c.q!=2:continue
                pair=c.pair.astype(int)
                key={**c.key,'dataset':'wmt'}
                e=cases.Cases(key,cases.coupled(c.p),cases.wmt_targets(c.n),pair,
                         np.random.default_rng(784021).integers(2,size=c.n)).check()
                facts.append(dict(**c.describe(),pred_error=float(np.mean((c.p[:,:,1]-pair)**2))))
                for cap in [.02,.1]:
                    rows.extend(sensitivity.tests(e,cap,0.,512))
            else:raise ValueError(command)
    write('esa/'+suffix+'.csv',rows)
    if facts:write('esa/more_'+suffix+'.csv',facts)
    print('done',suffix,len(rows),'elapsed',round(time.monotonic()-t,2))


if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],int(sys.argv[3]))

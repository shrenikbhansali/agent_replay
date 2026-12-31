"""How often do pair summaries and sparse tables hide changes of model?"""
from itertools import combinations
from pathlib import Path
import numpy as np
import sys,os,json
from rank2.census_field import get,cluster_trials,FIELDS,PPE,sha
from rank2.decision import save
from rank2.trajectory import exact,describe
from rank2.utility import auc

def profile_check(z):
    # Minimum sup-norm distance from nonincreasing cone.
    return (z-np.minimum.accumulate(z,axis=-1)).max(-1)/2

def run(name,out):
    x=get(name)
    n,t,j=x.s.shape
    prof,p,den,num,d,w=exact(x.y,x.s)
    q=auc(x.y,x.s);valid=np.isfinite(q[:,0])
    assert valid.any()
    u=prof@w
    q0=q[valid].mean(0);mu=u.mean(0);x0=prof.mean(0)
    seed=18430000+1000*FIELDS.index(name)
    rng=np.random.default_rng(seed)
    raw={}
    for step in range(32):
        c=cluster_trials(x,rng,128)
        a=c[:,valid]@q[valid]/c[:,valid].sum(1,keepdims=True)
        z=(c@prof.reshape(n,-1)).reshape(len(c),j,t)
        v=z@w
        e=v-mu
        r=z-x0
        all_f=np.abs(e).max(2)
        pair_f=np.ptp(e,axis=1).max(1)
        sz=dict(qband=np.ptp(a-q0,axis=1),fband=pair_f,individual=all_f,
           global_max=all_f.max(1),both=np.maximum(pair_f,np.ptp(a-q0,axis=1)),
           monotone=profile_check(-r),monotone_2sided=np.ptp(r,axis=2)/2,
           monotone_all=np.ptp(r,axis=2).max(1)/2,
           decline_all=np.ptp(e,axis=2).max(1),profile_all=np.abs(r).max((1,2)))
        for k,v in sz.items():raw.setdefault(k,[]).append(v)
    bands={k:np.quantile(np.concatenate(v),[.95,1-.05/len(FIELDS)],axis=0).tolist() for k,v in raw.items()}
    rec=describe(x.y,x.s,x.models,x.strata)
    np.testing.assert_allclose(mu,rec['utility'],atol=1e-13,rtol=0)
    qbest=np.flatnonzero(q0>=q0.max()-1e-13)
    def contrast(idx):
        delta=mu.max(0)-mu[idx].mean(0)
        return dict(indices=list(map(int,idx)),gap=delta.tolist(),worst=float(delta.max()),at=int(delta.argmax())+1)
    pref=contrast(qbest)
    rec.update(name=name,job=os.environ['SLURM_JOB_ID'],code=sha(Path(__file__)),
       field_program=sha(Path(__file__).with_name('census_field.py')),source=x.meta,
       clusters=len(set(x.clusters)),strata={str(k):int(v) for k,v in zip(*np.unique(x.strata,return_counts=True))},
       seed=seed,draws=4096,mixtures=int(valid.sum()),auc=q0.tolist(),auc_loss=pref,
       pair_loss=contrast(rec['leaders'][1]),bands=bands,
       distance=profile_check(x0).tolist(),positive_variation=np.maximum(0,np.diff(x0,axis=1)).sum(1).tolist(),
       worst_decline=(np.maximum.accumulate(mu,axis=1)-mu).max(1).tolist(),
       class_counts=np.bincount(x.y.sum(1).astype(int),minlength=t+1).tolist())
    if name in PPE:
        a=x.meta['released_valid']
        rec.update(released_loss=contrast([i for i,y in enumerate(a) if y==max(a)]))
    # All budgets in this census have power-of-two T.
    ks=[k for k in range(2,t+1) if k&(k-1)==0]
    assert ks[-1]==t
    grid=np.array([[round(10000*int(v)/int(d[k-1])) for k,v in enumerate(row,1)] for row in num])
    from fractions import Fraction as Q
    for a in range(j):
        for k in ks:grid[a,k-1]=round(Q(int(num[a,k-1])*10000,int(d[k-1])))
    common=[i for i in range(j) if all(grid[i,k-1]==grid[:,k-1].max() for k in ks)]
    rec.update(power_leaders=common,grid_misses=[])
    for i in common:
        gap=max((float(mu[:,k-1].max()-mu[i,k-1]) for k in range(2,t+1) if k not in ks),default=0)
        rec['grid_misses'].append(gap)
    for r in rec['pairs']:
        i,a=r['i'],r['j']
        b=mu[i]-mu[a]
        r.update(auc_gap=float(q0[i]-q0[a]),end=float(b[-1]),auc_vs_curve=bool(
          (q0[i]>q0[a]+1.e-12 and r['low']<0) or (q0[i]<q0[a]-1.e-12 and r['high']>0)))
        r['auc_reverse_strength']=float(max(0,min(abs(r['auc_gap']),-np.sign(r['auc_gap'])*b.min() if r['auc_gap']>=0 else b.max())))
    print(name,n,j,rec['counts'],'AUC loss',round(100*pref['worst'],3),'pair',round(100*rec['pair_loss']['worst'],3),
          'power',rec['grid_misses'],flush=True)
    save(out/(name+'_census.json'),rec)

if __name__=='__main__':
    for n in sys.argv[1:] or FIELDS:run(n,Path(os.environ['RANK_PRIVATE']))

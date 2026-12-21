"""Sharp brackets and exact design error for fixed label budgets, before any endpoint targeting."""
import argparse,math
from stats_io import *
from cases import stream,main_task
from minimax import pair_projection
from finite import FinitePlan
from audit import Audit


def project(c,f):
    n=c.n;q=c.q
    support=c.mu>0
    hidden=c.edge
    projs={}
    # Compress repeated graphs/scores before solving small LPs. All score vectors fixed.
    keys=[(mask.tobytes(),np.where(mask,score,0.).astype('<f8').tobytes()) for mask,score in zip(support,f)]
    for i,key in enumerate(keys):
        if key in projs:continue
        projs[key]=pair_projection(support[i].reshape(q,q),f[i].reshape(q,q),True)
    plan=FinitePlan([projs[k] for k in keys])
    mapping=np.cumsum(support,1)-1
    truth=mapping[np.arange(n),hidden]
    assert np.array_equal([p.f[z] for p,z in zip(plan.plans,truth)],f[np.arange(n),hidden])
    return plan,truth


def targeted_variance(m1,m2,b):
    """Total variance due to simple random sampling without replacement of realized residuals.

    m1,m2 give each row's first and second moments over its two endpoints.
    """
    n=len(m1)
    if b>=n:return 0.
    assert b>0
    ebar2=((m1.sum())**2+np.sum(m2-m1**2))/n**2
    return max(0.,(n-b)/(b*(n-1))*(m2.mean()-ebar2))


def independent(a,e,ends,b):
    ix=np.arange(a.n)
    truth=a.f[ix,e]
    def select(z):return z[ix[:,None],ends]
    p=b/a.n
    v=targeted_variance(truth,truth**2,b)
    r=truth[:,None]-select(a.mean)
    va=targeted_variance(r.mean(1),(r**2).mean(1),b)
    # A fixed-size uniform design has exactly the same pointwise unbiasedness as Bernoulli.
    # Only the cross-unit covariance terms change.
    rule=a.optimal(a.rates(p))
    single=select(rule.one)
    mean=single.mean(1)
    rb=rule.both[ix,e]-mean
    vg=(1-p)*np.sum((single[:,0]-single[:,1])**2/4)/a.n**2
    vg+=p*p*targeted_variance(rb,rb**2,b)
    return dict(srs_rmse=math.sqrt(v),aipw_rmse=math.sqrt(va),graph_rmse=math.sqrt(vg))


def price(c,task,full,raw):
    f=c.targets[task]
    plan,state=project(c,f)
    mom=plan.moments(state)
    a=Audit(c.mu,f)
    ix=np.arange(c.n)
    score=f[ix,c.edge]
    base=dict(**c.key,task=task,truth=score.mean(),first_ambiguous=a.ambiguous[ix,c.log].mean(),
           expected_ambiguous=a.ambiguous[ix[:,None],c.vertices].mean(),
           r4=np.isclose(plan.delta,.25).mean(),r6=np.isclose(plan.delta,1/6).mean())
    if raw is not None:
        h=np.array([p.h for p in plan.plans])
        np.savez_compressed(raw,delta=plan.delta,kappa2=plan.kappa2,first_var=mom[0],resid=mom[1],f=score,
             logged=c.log,value=h[ix,c.log],minimum=a.minimum[ix,c.log],maximum=a.maximum[ix,c.log])
    fractions=[.002,.005,.01,.02,.05,.1,.25,.5,1.] if full else [.02,.1]
    budgets=set([0,1,5,10]+[int(c.n*p) for p in fractions])
    for b in sorted(budgets):
        k=plan.certificate(b)
        assert c.n==k['n']
        hard=plan.offline(mom,b)
        raw_est=plan.offline(mom,b,shrink=False)
        assert hard['rmse']<=k['upper']+1e-7
        data=dict(**base,**k,fraction=b/c.n,hard_rmse=hard['rmse'],hard_bias=hard['bias'],
                    no_shrink=raw_est['rmse'],hard_first_var=hard['first_var'],hard_resid_var=hard['resid_var'])
        if b:
            data.update(independent(a,c.edge,c.vertices,b))
        if b==0 or b==int(.02*c.n):
            req=plan.sample(b,np.random.default_rng(2995031))
            out=plan.estimate(c.log,req,{i:state[i] for i in req.unique})
            assert len(req.unique)<=b
            data.update(realized_est=out,realized_unique=len(req.unique))
        yield data


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('subset',choices=['wmt0','routes','rubric','judgment','utility','wmt'])
    ap.add_argument('--models',nargs='+',default=['olmo1'])
    ap.add_argument('--seeds',nargs='+',type=int,default=[11,23,47])
    ap.add_argument('--hold',action='store_true')
    ap.add_argument('--full',action='store_true')
    ap.add_argument('--suffix',default='')
    a=ap.parse_args()
    out=RES/'price'/(a.subset+a.suffix)
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for c in stream(a.subset,a.models,a.seeds,a.hold):
        print(c.key,flush=True)
        for key,f in c.targets.items():
            main=key==main_task(c)
            path=out/('_'.join(map(str,[*c.key.values(),key]))+'.npz')
            data=list(price(c,key,a.full or main,path))
            rows.extend(data)
            q=next(r for r in data if r['b']==int(.02*c.n))
            print(key,q['n'],q['b'],q['method'],'d, lower/upper, truth rmse; uniform / aipw / graph',
                  *[round(100*q[k],4) for k in ('d','lower','upper','hard_rmse','srs_rmse','aipw_rmse','graph_rmse')])
        write(str(out/'summary.csv'),rows)


if __name__=='__main__':main()

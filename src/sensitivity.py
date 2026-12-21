"""Check dependence in the working law, plus a conditional expectation baseline."""
from stats_io import *
import cases
import capped
import argparse
from audit import Audit
from price_runs import independent,targeted_variance
import math
import time

RHOS=(0.,.25,.50,.75,.95,1.)


def rao_blackwell(a,e,V,b):
    n=a.n
    ix=np.arange(n)
    plain=independent(a,e,V,b)
    y=a.f[ix,e]
    h=a.mean[ix[:,None],V]
    alpha=h.mean(1)
    var=.25*(h[:,0]-h[:,1])**2
    p=b/n
    first=(1-p)*var.sum()/n**2
    other=targeted_variance(y-alpha,(y-alpha)**2,b)
    var_full=first+other
    saving=(1-p)**2/p*var.sum()/n**2
    assert abs(plain['aipw_rmse']**2-var_full-saving)<1e-10
    return dict(**plain,rb_rmse=np.sqrt(var_full),rb_saving=saving,rb_first=first,rb_second=other)


def stream(name,model,seed,rho):
    if name=='wmt':
        import wmt_data as wd
        for split in wd.SPLITS:
            yield from cases.wmt(split,model,seed,rho=rho)
    elif name=='routes':
        assert model=='olmo1' and rho==0
        for dataset in ['bank','clinc']:yield cases.route(dataset,seed)
    else:
        for c in cases.ratings(name,seed,model,rho=rho):
            assert c.key['split']=='development'
            if not rho or c.key['change'] in ('criterion','quality_length','preference'):yield c


def simulate(c,s,method,b,reps,order='variance'):
    n=c.n
    ix=np.arange(n)
    e=c.edge
    vertices=c.vertices
    first=capped.offline_variances(s,c).sum()/n**2
    rng=np.random.default_rng(951273)
    errors=np.empty(reps)
    paid=np.empty(reps)
    for i in range(reps):
        x=vertices[ix,rng.integers(2,size=n)]
        plan=s.design(x,b,order)
        bias,v=plan.conditional_error(s.G[ix,e,x]-s.center[ix,x],n)
        assert abs(bias)<1e-8 and plan.spent<=b
        errors[i]=v;paid[i]=plan.spent
    rmse=math.sqrt(first+errors.mean())
    se=errors.std(ddof=1)/math.sqrt(reps)/max(1e-14,2*rmse)
    return dict(method=method,rmse=rmse,rmse_mc_se=se,first_rmse=math.sqrt(first),
                expected=paid.mean(),minimum=int(paid.min()),maximum=int(paid.max()),max_bias=s.gap,reps=reps)


def tests(c,frac,rho,reps,main=True):
    task=cases.main_task(c)
    f=c.targets[task];a=Audit(c.mu,f)
    n=c.n
    B=int(n*frac);p=B/n
    truth=f[np.arange(n),c.edge]
    base=dict(**c.key,rho=rho,task=task,n=n,cap=frac,B=B,truth=truth.mean(),
         **rao_blackwell(a,c.edge,c.vertices,B))
    cs=capped.Surrogate.conditional(a)
    yield dict(**base,**simulate(c,cs,'aipw_by_mean',B,reps,'mean'))
    yield dict(**base,**simulate(c,cs,'aipw_by_sd',B,reps))
    rb=capped.Surrogate.projected(a,(1-p)*a.mean)
    yield dict(**base,**simulate(c,rb,'rb_projected',B,reps))
    opt=capped.Surrogate.inverse(a,a.optimal(a.rates(p)))
    yield dict(**base,**simulate(c,opt,'inverse_fixed',B,reps))
    rule,z=capped.joint_alloc(a,p)
    opt=capped.Surrogate.inverse(a,rule)
    yield dict(**base,**simulate(c,opt,'inverse_opt',B,reps),
          dual_gap=z[-1,1],relgap=z[-1,1]/max(1e-12,z[-1,0]),its=len(z)-1)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('model')
    ap.add_argument('seed',type=int)
    ap.add_argument('--reps',type=int,default=256)
    a=ap.parse_args()
    sub='sensitivity'
    (RES/sub).mkdir(exist_ok=True)
    name=f'{a.dataset}_{a.model}_{a.seed}'
    rows=[];start=time.monotonic()
    for rho in ([0.] if a.dataset=='routes' else RHOS):
        for c in stream(a.dataset,a.model,a.seed,rho):
            for p in ([.02,.10] if a.dataset=='wmt' else [.02]):
                data=list(tests(c,p,rho,a.reps))
                rows+=data
                print(rho,c.key['change'],c.key['split'],p,'seconds',round(time.monotonic()-start,2),
                      'rmse',*[round(q['rmse']*100,3) for q in data])
        write(f'{sub}/{name}.csv',rows)
    print('complete',len(rows))


if __name__=='__main__':main()

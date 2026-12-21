"""Capped reviews with post-log fixed-size sampling, exact integration over the second stage."""
import argparse,time
from stats_io import *
import cases
from capped import *
from price_runs import project,independent


def variants(a,c,f,b,tracefile):
    p=b/c.n
    midpoint=Surrogate.conditional(a,True)
    yield 'eligible',midpoint,'uniform',False,{}
    widths=midpoint.width[midpoint.eligible]
    if not len(widths) or np.ptp(widths)<EPS:
        yield 'cond_minimax',midpoint,'uniform',True,{}
    yield 'width',midpoint,'width',False,{}
    aug=Surrogate.conditional(a)
    yield 'aipw_eligible',aug,'uniform',False,{}
    yield 'aipw_by_mean',aug,'mean',False,{}
    yield 'aipw_by_sd',aug,'variance',False,{}
    yield 'inverse_fixed',Surrogate.inverse(a,a.optimal(a.rates(p))),'variance',False,{}
    plan,truth=project(c,f)
    h=np.array([p.h for p in plan.plans])
    yield 'minimax_project',Surrogate.projected(a,h),'variance',False,dict(d=plan.d)
    sol,history=joint_alloc(a,p)
    np.savetxt(tracefile,history,delimiter=',',header='mu_variance,duality_gap,mu_budget')
    gap=history[-1,1]
    diag=dict(ref_initial=history[0,0],ref_optimized=history[-1,0],dual_gap=gap,
              dual_gap_fraction=gap/max(1e-10,history[-1,0]),iterations=len(history)-1,
              expected_proxy=history[-1,2],provisional_actual=np.mean(sol.rate[np.arange(c.n)[:,None],c.vertices]))
    yield 'inverse_opt',Surrogate.inverse(a,sol),'variance',False,diag


def assess(c,f,b,s,ordering,shrink,reps,savefile):
    ix=np.arange(c.n)
    first=offline_variances(s,c)
    first_var=first.sum()/c.n**2
    edges=c.edge
    true=f[ix,edges]
    vertices=c.vertices
    # Exact first stage for all supported prospective rules. The conditional competitor
    # shrinks toward midpoints, and has zero first-stage variance before shrinkage.
    assert np.max(abs(s.G[ix[:,None],edges[:,None],vertices].mean(1)-true))<1e-7
    if shrink:assert first_var<1e-12
    logs=np.random.default_rng(951273)
    biases=np.empty(reps);errors=np.empty(reps);costs=np.empty(reps)
    for r in range(reps):
        v=vertices[ix,logs.integers(2,size=c.n)]
        pl=s.design(v,b,ordering,shrink=shrink)
        bias,var=pl.conditional_error(s.G[ix,edges,v]-s.center[ix,v],c.n)
        assert pl.spent<=b
        biases[r]=bias;errors[r]=var+bias*bias;costs[r]=pl.spent
    if not shrink:assert max(abs(biases))<1e-9
    D=c.D
    v=c.log
    plan=s.design(v,b,ordering,shrink=shrink)
    sel=plan.select(np.random.default_rng(1000017))
    obs=c.pair[sel,1-D[sel]]
    actual=s.estimate(v,plan,sel,obs)
    bias,cond=plan.conditional_error(s.G[ix,edges,v]-s.center[ix,v],c.n)
    latent=s.G[ix,edges,v]
    np.savez_compressed(savefile,endpoints=v,chosen=sel,labels=obs,sizes=plan.sizes,draws=plan.draws,
         stratum=plan.order,prob=plan.inclusion(sel),impute=s.center[ix,v],target=latent,
         gamma=plan.gamma,budget=b,truth=true,first_var=first,eligible=s.eligible[ix,v],error2=errors,cost=costs)
    rmse=math.sqrt(first_var+errors.mean())
    stderr=errors.std(ddof=1)/math.sqrt(reps)/max(1e-12,2*rmse)
    return dict(rmse=rmse,rmse_mc_se=stderr,first_rmse=math.sqrt(first_var),second_rmse=math.sqrt(errors.mean()),
         mean_spent=costs.mean(),max_spent=costs.max(),min_spent=costs.min(),mean_bias=biases.mean(),unbias_check=s.gap,
         se_bias=biases.std(ddof=1)/math.sqrt(reps),actual=actual,actual_spent=len(sel),eligible=len(plan.idx),
         realized_target=latent.mean(),conditional_bias=bias,conditional_variance=cond,conditional_rmse=math.sqrt(cond+bias**2),
         reps=reps,path=str(savefile.relative_to(ROOT)))


def run(c,p,task,reps,out):
    f=c.targets[task]
    b=int(c.n*p)
    assert b>0
    a=Audit(c.mu,f)
    truth=np.mean(f[np.arange(c.n),c.edge])
    base=dict(**c.key,task=task,n=c.n,budget=p,b=b,truth=truth)
    name='_'.join(map(str,[*c.key.values(),task,b]))
    uniform=independent(a,c.edge,c.vertices,b)
    print(name,'uniform',*[round(v*100,4) for v in uniform.values()])
    for method,s,order,shrink,more in variants(a,c,f,b,out/(name+'_trace.csv')):
        d=assess(c,f,b,s,order,shrink,reps,out/(name+'_'+method+'.npz'))
        print(' ',method,round(100*d['rmse'],4),'+-',round(100*d['rmse_mc_se'],5),
              'cost',round(d['mean_spent'],2),'gap',round(more.get('dual_gap_fraction',-1.),5))
        yield dict(**base,method=method,**d,**more,**uniform)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('subset',choices=['wmt0','routes','rubric','judgment','utility','wmt'])
    ap.add_argument('--models',nargs='+',default=['olmo1'])
    ap.add_argument('--seeds',nargs='+',type=int,default=[11,23,47])
    ap.add_argument('--budget',nargs='+',type=float,default=[.02])
    ap.add_argument('--tasks',nargs='+',default=['main'])
    ap.add_argument('--hold',action='store_true')
    ap.add_argument('--suffix',default='')
    ap.add_argument('--reps',type=int,default=256)
    a=ap.parse_args()
    out=RES/'capped'/(a.subset+a.suffix)
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for c in cases.stream(a.subset,a.models,a.seeds,a.hold):
        for task in a.tasks:
            if task=='main':task=cases.main_task(c)
            for p in a.budget:
                start=time.monotonic()
                rows.extend(run(c,p,task,a.reps,out))
                write(str(out/'summary.csv'),rows)
                print('seconds',round(time.monotonic()-start,3),flush=True)


if __name__=='__main__':main()

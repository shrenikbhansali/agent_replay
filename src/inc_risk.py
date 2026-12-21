"""Replays and simple working controls. Exact conditional second moment, randomized log."""
from inc import *
import time
import functools
import square as sq
import square_risk as sr
import rare
import rare_risk as rr
import direct as di

FRACTIONS=(.2,2,10)


def info(count):
    a,t,c,d=count/count.sum()
    x,y=a+t,d+t
    z=min(x,y);other=min(1-x,1-y)
    s=min(z,other)
    L=max(0.,x+y-1)
    phi=lambda p:np.sqrt(max(0.,p*(z-p)))
    cond=lambda p:.5*(np.sqrt(max(0.,p*(x-p)))+np.sqrt(max(0.,p*(y-p))))
    return dict(t=t,x=x,y=y,D=z,I=other,G=np.sqrt(min(a,d)*min(t,c)),C=s*.5,
                G_elig=phi(t),C_elig=phi(max(L,z/2)),G_cond=cond(t),
                C_cond=cond(max(L,x*y/(x+y))) if x+y else 0.)


@functools.lru_cache(None)
def mixt(pc,tag):return di.Direct(pc/100,tag=='two_minimax')


def simulate(key,count,seed,reps=65536,fracs=FRACTIONS):
    n=count.sum()
    truth=count@sq.SCORE/n
    specs=info(count)
    base={**key,**specs,'reps':reps}
    tabs=rr.split_tables(count,reps,np.random.default_rng(seed))
    full=tabs.sum(1)
    log=sr.logs(full)
    m=log.sum(-1)
    direct=log[:,[0,3]]
    eligible=m[:,[0,3]]
    condvar=direct.prod(-1)/np.maximum(1,eligible*(eligible-1))
    denom=m.reshape(-1,2,2).sum(-1)
    assert denom.min()>0
    x=m[:,0]/denom[:,0];y=m[:,3]/denom[:,1]
    l=(x+y-1).clip(0.);u=np.minimum(x,y)
    halves=[sr.Half(tabs[:,j],tabs[:,1-j]) for j in range(2)]
    assert all(not h.edge.any() for h in halves)
    rare_choice=[rare.rarest(h.c) for h in halves]
    dir_choice=[di.single(*di.margin(h.c),1.,'rare') for h in halves]
    Ms,coef=rr.ambiguity(full)
    for pc in fracs:
        B=n//500 if pc==.2 else int(n*pc)//100
        bills=[(B+1)//2,B//2]
        assert B>=2
        bestloss=None
        def add(name,err,var,paid,impossible=None,choice=None,task=0):
            nonlocal bestloss
            err,var,paid=np.broadcast_arrays(err,var,paid)
            assert paid.max()<=B and paid.min()>=0 and np.all(var>=-1e-16)
            err=np.broadcast_to(err,(reps,));var=np.broadcast_to(var,(reps,))
            loss=err**2+var
            if name=='cross_rare' and task==0:bestloss=loss
            comp=loss-bestloss
            assert np.isfinite(loss).all()
            s=lambda a:np.std(a,ddof=1)/np.sqrt(reps)
            e=dict(**base,percent=pc,task=sq.OBJ[task],method=name,B=B,rmse=np.sqrt(loss.mean()),mse_se=s(loss),mean_error=err.mean(),
                mean_error_se=s(err),mean_spent=paid.mean(),min_spent=paid.min(),max_spent=paid.max(),
                first_rms=np.sqrt(np.mean(err**2)),second_rms=np.sqrt(var.mean()))
            if task==0:e.update(rare_diff=comp.mean(),paired_se=s(comp))
            if impossible is not None:
                e.update(impossible_spend=np.mean(impossible),prob_impossible=np.mean([np.isin(z,[1,2]) for z in choice]),
                         p_empty=(paid==0).mean(),p_capped=(paid<B).mean())
            return e
        for i,name in enumerate(['cross_rare','direct_rare','fixed_0','fixed_1','fixed_2','fixed_3','single_prod','single_minimax']):
            if i==0:choice=rare_choice
            elif i==1:choice=dir_choice
            elif i in range(2,6):choice=[np.full(reps,i-2)]
            else:choice=[di.single(*di.margin(h.c),pc/100,name.split('_')[1]) for h in halves]
            folds=[rr.orientation_eval(t,z) for t,z in zip([full] if len(choice)==1 else [h.t for h in halves],choice)]
            amounts=[B] if len(folds)==1 else bills
            mu=sum((N/n)*v for N,v,c,M in folds)-truth
            var=sum((N/n)**2*c*(1/b-1/M.clip(1)).clip(0.)[:,None] for b,(N,v,c,M) in zip(amounts,folds))
            paid=sum(np.minimum(b,M) for b,(_,_,_,M) in zip(amounts,folds))
            imp=sum(np.isin(z,[1,2])*np.minimum(b,M) for b,z,(_,_,_,M) in zip(amounts,choice,folds))
            for j in range(4 if i<2 else 1):yield add(name,mu[:,j],var[:,j],paid,imp,choice,j)
        for name,point in [('zero',np.zeros_like(l)),('net_positive',l),('upper',u),('midpoint',.5*(l+u)),('product',x*y)]:
            yield add(name,point-truth[0],0.,0.)
        for j in range(4):
            yield add('srs',0.,rr.var_simple(n,count)[j]*(1/B-1/n),B,task=j)
        yield add('eligibility',0.,coef[:,0]*(1/B-1/Ms[:,0].clip(1)).clip(0.),np.minimum(B,Ms[:,0]))
        for how in ('equal','prop','neyman'):
            alloc=di.conditional_plan(m,B,how)
            assert ((eligible>=alloc)&((alloc>0)|(eligible==0))).all()
            var=((eligible/n)**2*condvar*(1/alloc.clip(1)-1/eligible.clip(1))).sum(1)
            yield add('cond_'+how,0.,var,alloc.sum(1))
        for name in ('two_prod','two_minimax'):
            mu=np.zeros(reps);var=np.zeros(reps)
            for h,b in zip(halves,bills):
                size,w=mixt(pc,name).set(h.c,b)
                quota=sq.redistribute(size,h.m,b)
                p=h.t[:,:,1]/h.side
                val=w*p[:,0]+(1-w)*p[:,1]
                co=(h.prop**2*h.var*(1/quota.clip(1)-1/h.m.clip(1)))
                v=w**2*co[:,0]+(1-w)**2*co[:,3]
                mu+=h.n/n*val
                var+=(h.n/n)**2*v
            yield add(name,mu-truth[0],var,B)
        for how in ['sq_reg','neyman_individual','aipw','inverse']:
            if how=='sq_reg':res=[h.candidate(b,sr.loadlib(pc,'reg')) for h,b in zip(halves,bills)]
            elif how=='neyman_individual':
                if np.any(sum((h.m>0).sum(1)>b for h,b in zip(halves,bills))):continue
                res=[h.stratified(b,True) for h,b in zip(halves,bills)]
            else:res=[h.control(b,how) for h,b in zip(halves,bills)]
            mu=sum(h.n/n*z[0] for h,z in zip(halves,res))
            v=sum((h.n/n)**2*z[1] for h,z in zip(halves,res))
            used=sum(z[2] for z in res)
            for j in range(4 if how=='sq_reg' else 1):
                yield add(how,mu[:,j],v[:,j],used[:,j] if used.ndim==2 else used,task=j)


def run(sid):
    p=directory(sid)
    a=load(p/'validated.json')
    z=arrays(p/'validated.npz',a['file'])
    t=time.monotonic()
    records=[]
    for k in csv_rows(p/'cases.csv'):
        print('replay',k['sid'],k['branch'],k['mode'],flush=True)
        y=z[k['branch']+'_'+k['mode']]
        true=np.bincount(2*y[:,0]+y[:,1],minlength=4)
        assert np.array_equal(true,[int(k[m]) for m in ('n00','n01','n10','n11')])
        out=list(simulate(k,true,int(k['seed_mc'])))
        print('pp',[(r['method'],round(100*r['rmse'],4)) for r in out if r['task']=='regression' and r['percent']==.2],
              'elapsed',round(time.monotonic()-t,2))
        records+=out
    write(f'increment/risks_{sid}.csv',records)


if __name__=='__main__':run(int(sys.argv[1]))

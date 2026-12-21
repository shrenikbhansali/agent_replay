"""Offline exact conditional variances; no use of labels by any sampling procedure."""
from stats_io import *
import argparse
import math
import missed
import ordinal_design as d
from capped import allocate_counts
import human


def variance_srs(param,pilot,totals,h,p):
    """Finite-corpus variance averaged analytically over both assignments and main sample."""
    A,f=param.table[:2]
    spent=pilot[0].sum(-1)
    M=param.N-spent
    assert (pilot.sum(-1)==spent).all()
    b=d.spend(p,M,param.budget-int(spent.sum()))
    nu=(totals-pilot)/M[:,None]
    first,_,_,res=d.moments(A,f,h,nu)
    assert nu.min()>=0 and np.allclose(nu.sum(-1),1.)
    v1=((M-b)[:,:,None]*first).sum(1)/param.n**2
    v2=((M*(M-b)/b*M/np.maximum(1,M-1))[:,:,None]*res).sum(1)/param.n**2
    used=(spent+b).sum(-1)
    return v1,v2,used,b+spent


def variance_wr(param,pilot,totals,h,p):
    """Variance and expected number of distinct labels, conditional on pilot multiplicities."""
    A,f=param.table[:2]
    M=param.N
    spent=pilot[0].sum(-1)
    assert (pilot.sum(-1)==spent).all() and np.min(p)>0
    b=param.budget-spent.sum()
    w=M/param.n
    nu=totals[None,:,:]/M[:,None]
    first,second,mean,_=d.moments(A,f,h,nu)
    v1=(w[:,None]*first).sum(1)/param.n
    v2=(((w**2/p)[:,:,None]*second).sum(1)-(w[:,None]*mean).sum(1)**2).clip(0.)/b
    # Conditional on counts of pilot states, identities are iid within a state.
    left=(totals*(1-1/np.maximum(totals,1))**pilot).sum(-1)
    uniques=M-left*(1-p/M)**b
    return v1,v2,uniques.sum(1),uniques


def row(key,param,name,pilots,values):
    a,b,used,types=values
    v=a+b
    reps=len(v)
    se=v.std(0,ddof=1)/np.sqrt(reps) if reps>1 else np.zeros(2)
    rms=np.sqrt(v.mean(0))
    err=se/np.maximum(2*rms,1e-20)
    order=types.mean(0)
    per=np.zeros(3)
    if len(order):per[param.ix]=order
    assert np.max(used)<param.budget+1e-7 and np.min(used)>=0
    return dict(**key,B=param.budget,n=param.n,q=param.q,pilots=pilots,method=name,replicates=reps,
          rmse_up=rms[0],rmse_down=rms[1],worst=max(rms),
          mc_se_up=err[0],mc_se_down=err[1],mse_se_up=se[0],mse_se_down=se[1],
          first_up=np.sqrt(a[:,0].mean()),first_down=np.sqrt(a[:,1].mean()),
          expected_unique=used.mean(),draw_minus=per[0],draw_plus=per[1],draw_tie=per[2])


def planned(case,budget,replicates,seed):
    P=d.Parameters(case.q,case.count,budget)
    true=case.law[P.ix]
    totals=np.rint(P.N[:,None]*true).astype(np.int64)
    assert np.array_equal(totals.sum(1),P.N)
    proxy=np.stack([human.product(case.p[case.index==t]).mean(0) for t in np.flatnonzero(P.ix)])
    srs=case.scores.var(0,ddof=1)*(1-budget/P.n)/budget
    yield row(case.key,P,'srs',0,(np.zeros((1,2)),srs[None,:],np.array([budget]),np.zeros((1,0))))
    # Both modes spend the same number of attempted draws. Only SRS assures B distinct labels.
    for wr in (True,False):
        risk=variance_wr if wr else variance_srs
        prefix='wr_' if wr else 'srs_'
        empty=np.zeros((1,)+totals.shape,dtype=int)
        for method in ('proportional','batch','proxy','oracle'):
            z=true if method=='oracle' else proxy
            h,p=P.decisions(P.N,empty,method,z,reserve=0.)
            yield row(case.key,P,prefix+method,0,risk(P,empty,totals,h,p))
        if wr:
            h,v=P.cyclic(true[None,:,:])
            p=d.fit_rates(v,P.N,reserve=1e-7)
            yield row(case.key,P,'wr_oracle_cyclic',0,risk(P,empty,totals,h,p))
        # Make both pilot-size settings reproducible for all methods.
        for pi,kind in enumerate(('one','sqrt')):
            b=P.pilot(kind,wr)
            if not b.sum():continue
            rng=np.random.default_rng(seed+int(wr)*7187+pi*79)
            if wr:
                pilot=np.stack([rng.multinomial(int(m),nu,size=replicates) for nu,m in zip(true,b)],1)
                methods=('cyclic','full')
            else:
                pilot=np.stack([rng.multivariate_hypergeometric(v,int(m),size=replicates) for v,m in zip(totals,b)],1)
                methods=('batch','allocate','cyclic','full','full_fixed','full_prop')
            for method in methods:
                h,p=P.decisions(P.N if wr else P.N-b,pilot,method)
                yield row(case.key,P,prefix+kind+'_'+method,int(b.sum()),risk(P,pilot,totals,h,p))


def conditional_inputs(case):
    """Compute conditional baselines for all possible first labels, evaluated at the released pair."""
    n=case.n;q=case.q
    sides=np.arange(q)
    x,y=case.pair.T
    x=np.column_stack((x,y))
    mean=np.empty((n,2,2))
    mid=np.empty_like(mean)
    active=missed.ACTIVE[case.index]
    for j in (0,1):
        # First outcome fixed at x[:,j]; candidate missing label runs from 0 to q-1.
        diff=(1-2*j)*(sides-x[:,j,None])
        feasible=np.stack((diff>0,diff<0),axis=2)*active[:,None,:]
        mean[:,j,:]=(case.p[:,1-j,:,None]*feasible).sum(1)
        mid[:,j,:]=.5*feasible.max(1)
    elig=mid.max(2)>0
    target=case.scores[:,None,:]
    assert np.max(abs(np.where(elig[:,:,None],0,mean-target)))<1e-10
    return elig,mean-target,mid-target,(mean*(1-mean)).sum(2).clip(0.)


def strata_var(x,N,b,n):
    M=N.copy()
    # x already sorted by stratum and ancillary bins.
    split=np.r_[0,np.cumsum(N)[:-1]]
    s=np.add.reduceat(x,split,axis=0)
    ss=np.add.reduceat(x*x,split,axis=0)-s*s/M[:,None]
    return ((M*(M-b)/b/np.maximum(M-1,1))[:,None]*ss.clip(0.)).sum(0)/n**2


def conditional(case,budgets,reps,seed):
    elig,raw,mid,var=conditional_inputs(case)
    n=case.n
    rng=np.random.default_rng(seed)
    estimates=np.zeros((3,len(budgets),reps,2));paid=np.zeros((len(budgets),reps))
    ns=np.arange(n)
    for i in range(reps):
        first=rng.integers(2,size=n)
        ids=np.flatnonzero(elig[ns,first]);m=len(ids)
        if not m:continue
        v=var[ids,first[ids]]
        order=np.argsort(v,kind='stable')
        x=raw[ids,first[ids]]
        u=mid[ids,first[ids]]
        c=(m/n)**2
        B=np.minimum(m,np.array(budgets))
        paid[:,i]=B
        if m==1:continue
        # SRSWOR on union of possibly nonzero scores with midpoint and proxy control variates.
        for j,y in enumerate((u,x)):
            estimates[j,:,i]=c*(1/B-1/m)[:,None]*y.var(0,ddof=1)
        if B.min()>=min(m,6):
            groups=min(m,6)
            size=m//groups+(np.arange(groups)<m%groups).astype(int)
            starts=np.r_[0,np.cumsum(size)[:-1]]
            total=np.add.reduceat(v[order],starts)
            sx=x[order]
            ss=(np.add.reduceat(sx*sx,starts,axis=0)-np.add.reduceat(sx,starts,axis=0)**2/size[:,None]).clip(0.)
            h=np.asarray([allocate_counts(size,total,int(b)) for b in B])
            estimates[2,:,i]=((size*(size-h)/h/np.maximum(1,size-1))@ss)/n**2
        else:
            for l,b in enumerate(B):
                groups=min(m,b,6)
                size=m//groups+(np.arange(groups)<m%groups).astype(int)
                total=np.add.reduceat(v[order],np.r_[0,np.cumsum(size)[:-1]])
                h=allocate_counts(size,total,int(b))
                estimates[2,l,i]=strata_var(x[order],size,h,n)
    for i,method in enumerate(('eligible_midpoint','eligible_product','stratified_product')):
        for l,B in enumerate(budgets):
            P=d.Parameters(case.q,case.count,B)
            yield row(case.key,P,method,0,(np.zeros((1,2)),estimates[i,l],paid[l],np.zeros((1,0))))


def run(case,reps,logs,quick=False):
    fractions=[.02,.05,.10,.25]
    fixed=[8,16,32,64,128]
    budgets=sorted(set([math.floor(case.n*u) for u in fractions]+fixed))
    budgets=[b for b in budgets if len(case.count)<=b<=case.n]
    if quick:budgets=budgets[:2]
    for B in budgets:
        yield from planned(case,B,reps,1009*B+741031)
    yield from conditional(case,budgets,logs,61249)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('dataset')
    p.add_argument('model')
    p.add_argument('seed',type=int)
    p.add_argument('--reps',type=int,default=1024)
    p.add_argument('--logs',type=int,default=512)
    p.add_argument('--quick',action='store_true')
    a=p.parse_args()
    rows=[]
    for case in missed.stream(a.dataset,a.model,[a.seed]):
        main=a.dataset=='wmt' and 'MBR' in case.key['change']
        if a.quick and not main:continue
        result=list(run(case,max(a.reps,4096 if main and not a.quick else 0),
                         max(a.logs,1024 if main and not a.quick else 0),a.quick))
        rows+=result
        print('Done',case.key,case.q,len(result))
        if main and case.q==3:
            for x in result:
                if x['B']==int(.02*case.n):print(x['method'],x['B'],round(100*x['worst'],4))
    path=RES/'ordinal'
    path.mkdir(exist_ok=True)
    name='_'.join([a.dataset,a.model,str(a.seed)]+(['quick'] if a.quick else []))
    write('ordinal/'+name+'.csv',rows)
    print('saved',len(rows),name)


if __name__=='__main__':main()

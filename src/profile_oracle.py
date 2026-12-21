"""Linear one-batch hindsight benchmark for arbitrary subsets of checkpoints.

Every panel has its own hard budget n. Each action assigns a different
subset of checkpoints to some predetermined number of rows uniformly.
No original output is given for free. Finite losses include the covariance
of different arms due to sampling without replacement.

The continuous optimum has a reproducible lower certificate from rescaled
dual vectors. Integer allocations give an upper bound, after reoptimizing
the linear estimator in the rounded design. A large gap is reported.
"""
import math,itertools
import numpy as np
import cvxpy as cp


def problem(counts,F,cost):
    counts=np.asarray(counts,dtype=np.int64)
    n=int(counts.sum())
    d=len(cost)
    masks=np.arange(1,2**d)
    labels=np.arange(len(counts))
    assert len(counts)==2**d and F.shape[0]==len(labels)
    prices=np.array([sum(c for i,c in enumerate(cost) if int(u)&(1<<i)) for u in masks])
    assert min(prices)>=1
    live=labels[counts>0]
    p=counts[live].astype(float)/n
    Z=(F[live]-p@F[live])*np.sqrt(p)[:,None]
    Q=[]
    for mask in masks:
        values=live&mask
        H=(values[:,None]==np.unique(values)[None,:])*np.sqrt(p)[:,None]
        Q.append(H/np.linalg.norm(H,axis=0))
    return n,Z,Q,prices


def actual(q,Z,Q):
    G=sum(h*(P@P.T) for h,P in zip(q,Q))
    v=np.linalg.solve(G,Z)
    h=[w*(P.T@v) for w,P in zip(q,Q)]
    # The closed-loop score must recover F minus a common constant.
    np.testing.assert_allclose(sum(P@a for P,a in zip(Q,h)),Z,atol=1e-10,rtol=1e-8)
    base=(Z**2).sum(axis=0)
    V=sum((a*a).sum(axis=0)/w for w,a in zip(q,h) if w>0)-base
    assert min(V)>-1e-11
    # All-zero-probability states can be completed on the positive full arm
    # for exact global balance, at zero cost in this table's variance.
    assert q[-1]>0
    return np.maximum(0,V)


def rounded(n,prices,x):
    """Minimum one full arm case. Debit integer overflow before refilling."""
    z=np.floor(n*np.clip(x,0,1)).astype(int)
    z[-1]=max(z[-1],1)
    while prices@z>n:
        j=(z-(np.arange(len(z))==len(z)-1)).argmax()
        assert z[j]>int(j==len(z)-1)
        z[j]-=1
    # Give priority to populated masks and deficits relative to the
    # relaxed allocation. Preserve both the bill and the number of rows.
    while (n-prices@z)>=min(prices) and z.sum()<n:
        ix=prices<=n-prices@z
        j=np.argmax(np.where(ix,(n*x-z)*prices,-np.inf))
        z[j]+=1
    assert z.sum()<=n and prices@z<=n and z[-1]>0
    return z


def solve(count_tables,F,cost,*,tol=2e-9):
    """Minimize the largest variance of the equal-panel aggregate.

    F is (2**d,M) for d binary test outcomes, M scores. The first price
    corresponds to the least significant bit. Panels have equal n, and the
    random partitions on different panels are independent. Among scores
    the maximum is taken after summing the panel-specific variances.
    """
    F=np.asarray(F,dtype=float)
    panels=[problem(c,F,cost) for c in count_tables]
    n=panels[0][0];L=len(panels);D=F.shape[1]
    assert all(x[0]==n for x in panels) and n>=sum(cost)
    scale=max(1.e-20,sum((z*z).sum() for _,z,_,_ in panels)/(L*D))
    ep=cp.Variable()
    obj=[0.]*D
    con=[];data=[]
    for _,raw,Q,prices in panels:
        Z=raw/np.sqrt(scale)
        x=cp.Variable(len(Q),nonneg=True)
        con.append(prices@x<=1.)
        h=[cp.Variable((P.shape[1],D)) for P in Q]
        eq=sum(P@a for P,a in zip(Q,h))==Z
        con.append(eq)
        for j in range(D):
            obj[j]+=sum(cp.quad_over_lin(a[:,j],x[i]) for i,a in enumerate(h))-(Z[:,j]@Z[:,j])
        data.append((x,Z,Q,prices,eq))
    budget=[o<=ep for o in obj]
    fit=cp.Problem(cp.Minimize(ep),con+budget)
    fit.solve(solver='CLARABEL',tol_gap_abs=tol,tol_feas=tol,tol_gap_rel=tol,max_iter=320)
    if fit.status not in ('optimal','optimal_inaccurate'):raise ArithmeticError(fit.status)
    lam=np.maximum(0.,np.array([float(q.dual_value) for q in budget]))
    lam[lam<1.e-7]=0.
    lam/=lam.sum()
    result=[]
    for x,Z,Q,prices,eq in data:
        W=-np.asarray(eq.dual_value)/2
        W[:,lam==0]=0.
        U=W/np.sqrt(np.where(lam>0,lam,1.))
        linear=(W*Z).sum()
        charge=max(np.sum((P.T@U)**2)/c for P,c in zip(Q,prices))
        lower=(max(0.,linear)**2/charge if charge>0 else 0.)-np.sum(Z**2*lam[None,:])
        counts=rounded(n,prices,np.asarray(x.value))
        risk=actual(counts/n,Z,Q)
        result.append(dict(mse=risk*scale/(n-1),lower=lower*scale/(n-1),
                           design=counts,spent=int(counts@prices),weights=lam))
    upper=np.sum([v['mse'] for v in result],axis=0)/L**2
    lower=sum(v['lower'] for v in result)/L**2
    estimate=fit.value*scale/(n-1)/L**2
    assert upper.max()>=lower-2.e-13 and estimate>=lower-2.e-9,(upper,lower,estimate)
    return dict(upper=float(max(upper)),lower=float(max(0,lower)),relaxation=float(estimate),
                gap=float((max(upper)-lower)/max(1.e-15,max(upper))),mse=upper,panels=result,status=fit.status)


def scores(d,mode):
    labels=np.arange(2**d)
    Y=(labels&1).astype(bool)
    X=[(labels&(1<<i))>0 for i in range(d-1,0,-1)]
    T=[Y&~x for x in X]
    U=[x&~Y for x in X]
    return np.array(dict(T=T,U=U,both=T+U)[mode],dtype=float).T


if __name__=='__main__':
    import sent_risk as sr
    rng=np.random.default_rng(4391)
    worst=0.
    for rep in range(25):
        c=rng.multinomial(9000,rng.dirichlet([1]*4))
        if rep%4==1:c[3]=0
        n=int(sum(c))
        result=solve([c],scores(2,'T'),[1,1])
        exact=sr.best_static(n,int(c[1]),int(c[1]+c[3]),int(c[2]+c[3]),0)[0]/n**2
        assert result['lower']<=exact+1e-13<=result['upper']+2e-13,(c,result,exact)
        worst=max(worst,result['gap'])
    print('2-bit compared 25 independently optimized masks, max relative width',worst)
    for rep in range(5):
        tables=[rng.multinomial(50000,rng.dirichlet([1]*8)) for i in range(7)]
        for mode in ('T','U','both'):
            res=solve(tables,scores(3,mode),[1,1,1])
            print(rep,mode,res['upper'],res['gap'],res['status'])
            assert res['gap']<.005

"""Dantzig-Wolfe formulation of MenuFlow. Columns are whole ranking policies."""
import numpy as np
from scipy.optimize import linprog
from rank2.mt_eval import rank_matrix
from rank2.flow import payoff

def column(y,w,p,mass):
    # Strict tie priority. Any such order attains the price objective.
    order=np.argsort(p-y,axis=1,kind='stable')
    policy=np.empty_like(y,dtype=float)
    np.put_along_axis(policy,order,mass[None,:],axis=1)
    return w@policy,float(w@(policy*y).sum(1)),policy

def solve(y,w,k,policy,*,limit=2000,tol=2.e-7):
    """Initial feasible policy with the required shares. Verify all reported numbers."""
    n,t=y.shape
    assert y.shape==policy.shape and w.shape==(n,) and 1<=k<=t and np.isfinite(y).all()
    assert min(w)>0 and abs(w.sum()-1)<1.e-10
    mass=rank_matrix(t)[k-1]
    assert policy.min()>-1.e-10 and abs(policy.sum(1)-1).max()<1.e-10
    assert np.max(np.cumsum(np.sort(policy,axis=1)[:,::-1]-mass,axis=1))<1.e-9
    q=w@policy
    avg=float(w@(y*policy).sum(1))
    shares=[q];val=[avg];prices=[None]
    # Price-zero column, then cyclic priorities to avoid fully artificial dual prices.
    mu=w@y
    for j in range(t):
        a=np.roll(mass,j)
        shares.append(a);val.append(float(mu@a));prices.append(None)
    price=np.zeros(t)
    best=np.inf
    for i in range(limit):
        a,v,_=column(y,w,price,mass)
        if i==0:oracle=v
        u=payoff(y,w,q,price,mass)
        assert abs(u-v-price@(q-a))<1.e-7
        if u<best:best=u;witness=price.copy()
        shares.append(a);val.append(v);prices.append(price)
        # Keep an explicit convex-combination constraint. Relax demand with
        # penalized positive and negative residuals to bound prices in the
        # restricted masters. The final answer still has to pass the original
        # feasible-policy checks. Row centering leaves the objective invariant.
        a0=y.mean(1)
        unit=max(float(np.ptp(y,axis=1).max()),1.e-3)
        eq=np.column_stack([np.array(shares).T-q[:,None],np.eye(t),-np.eye(t)])
        eq=np.vstack([eq,np.r_[np.ones(len(shares)),np.zeros(2*t)]])
        c=np.r_[(w@a0-np.array(val))/unit,np.full(2*t,float(t+1))]
        for method,presolve in [('highs-ds',True),('highs-ds',False),('highs-ipm',False)]:
            r=linprog(c,A_eq=eq,b_eq=np.r_[np.zeros(t),1.],method=method,options={
                'presolve':presolve,'primal_feasibility_tolerance':1.e-9,
                'dual_feasibility_tolerance':1.e-9,'ipm_optimality_tolerance':1.e-10})
            if r.success:break
        assert r.success,(i,k,t,r.message)
        raw=r.x[:len(shares)]
        value=float(raw@val)
        loss=best-value
        if abs(loss)<=tol and abs(eq[:-1,:len(shares)]@raw).sum()<=1.e-8:break
        price=-r.eqlin.marginals[:t]*unit
        price=price-price.min()
    else:raise RuntimeError(('too many pricing iterations',k,t,loss))
    # Check the final sparse support from scratch, including the initial column.
    x=np.maximum(raw,0)
    x/=x.sum()
    final=np.zeros_like(policy,dtype=float)
    for j in np.flatnonzero(x>0):
        if j==0:col=policy
        elif j<=t:col=np.roll(mass,j-1)
        else:col=column(y,w,prices[j],mass)[2]
        final+=x[j]*col
    low=float(w@(final*y).sum(1))
    err=float(abs(w@final-q).sum())
    assert abs(final.sum(1)-1).max()<1.e-9 and final.min()>-1.e-10
    assert np.max(np.cumsum(np.sort(final)[:,::-1]-mass,axis=1))<1.e-9
    assert err<=1.e-7 and abs(low-value)<1.e-6
    assert best>=max(avg,float(mu@q))-1.e-6 and abs(best-low)<1.e-6
    return dict(flow=low,upper=best,oracle=oracle,residual=err,price=witness.tolist(),
        iterations=i+1,support=int((x>0).sum()),grade=avg,mix=float(mu@q))

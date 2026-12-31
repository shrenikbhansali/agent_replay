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
        # Every column has total mass one. Keep all t rows, omitting a separate
        # sum constraint. Its dual constant is absorbed into all t prices.
        eq=np.array(shares).T
        r=linprog(-np.array(val),A_eq=eq,b_eq=q,method='highs-ds',
            options={'primal_feasibility_tolerance':1.e-10,'dual_feasibility_tolerance':1.e-9})
        assert r.success,r.message
        if best+r.fun<=tol:break
        price=-r.eqlin.marginals
        price=price-price.min()
    else:raise RuntimeError(('too many pricing iterations',k,t,best+r.fun))
    # Check the final sparse support from scratch, including the initial column.
    x=np.maximum(r.x,0)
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
    assert err<=1.e-7 and abs(low+r.fun)<1.e-6
    assert best>=max(avg,float(mu@q))-1.e-6 and abs(best-low)<1.e-6
    return dict(flow=low,upper=best,oracle=oracle,residual=err,price=witness.tolist(),
        iterations=i+1,support=int((x>0).sum()),grade=avg,mix=float(mu@q))

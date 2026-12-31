"""Budget-aware counterfactual allocation at the observed system shares.

Numerical optimization on the fixed table. Lower values use a feasible flow
up to the reported numerical residual. Upper values are obtained by sorting
independently at the returned system prices, without reading solver statuses
as evidence of optimality.
"""
from math import comb
import itertools
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from rank2.mt_eval import rank_matrix

def payoff(y,w,q,p,mass):
    return float(q@p + w@(np.sort(y-p,axis=1)[:,::-1]@mass))

def direct(y,w,q,k):
    """Exponential-in-t independent subset formulation for tiny tests."""
    n,t=y.shape
    menus=np.array(list(itertools.combinations(range(t),k)))
    ids=np.tile(menus,(n,1))
    item=np.repeat(np.arange(n),len(menus))
    obj=-y[item[:,None],ids]
    a=sparse.kron(sparse.eye(len(ids)),np.ones((1,k)),format='csr')
    b=sparse.csr_matrix((np.ones(ids.size),(ids.ravel(),np.arange(ids.size))),shape=(t,ids.size))
    r=linprog(obj.ravel(),A_eq=sparse.vstack((a,b)),b_eq=np.r_[w[item]/len(menus),q],method='highs-ds')
    assert r.success,r.message
    return -r.fun

class MenuFlow:
    def __init__(self,y,w,k):
        n,t=y.shape
        assert 1<=k<=t and w.shape==(n,) and np.all(w>0.) and abs(sum(w)-1)<1.e-10
        assert np.isfinite(y).all()
        self.y,self.w,self.k=y,w,k
        self.mass=a=rank_matrix(t)[k-1]
        self.oracle=float(w@(np.sort(y,axis=1)[:,::-1]@a))
        diff=a-np.r_[a[1:],0.]
        assert diff.min()>=0
        sizes=np.flatnonzero(diff>0)+1
        assert abs(diff[sizes-1]@sizes-1)<1.e-12
        self.layers=len(sizes)
        self.scale=n*100.
        # For a fixed row and layer r, the sum of selected masses is
        # exactly r times the individual slot cap for that layer.
        cap=(self.scale*w[:,None]*diff[sizes-1]).ravel()
        self.demand=cap*np.tile(sizes,n)
        h=len(cap);self.h=h
        self.cost=-np.repeat(y,len(sizes),axis=0).ravel()
        rows=sparse.kron(sparse.eye(h),np.ones((1,t)),format='csr')
        cols=sparse.csr_matrix((np.ones(h*t),(np.tile(np.arange(t),h),np.arange(h*t))),shape=(t,h*t))
        self.eq=sparse.vstack((rows,cols),format='csc')
        self.bounds=np.column_stack([np.zeros(h*t),np.repeat(cap,t)])
        self.cap=cap
    def solve(self,q):
        y,w=self.y,self.w
        n,t=y.shape
        assert q.shape==(t,) and q.min()>-1.e-12 and abs(q.sum()-1)<1.e-10
        assert max((np.sort(q)[::-1]-self.mass).cumsum())<1.e-10
        r=linprog(self.cost,A_eq=self.eq,b_eq=np.r_[self.demand,q*self.scale],
            bounds=self.bounds,method='highs-ds',
            options={'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
        assert r.success,r.message
        f=r.x.reshape(self.h,t)
        ans=f.reshape(n,self.layers,t).sum(axis=1)/self.scale
        err=max(np.abs(f.sum(axis=1)-self.demand).sum(),max(0.,-f.min()),
            np.maximum(f-self.cap[:,None],0).sum(),np.abs(ans.sum(0)-q).sum()*self.scale)/self.scale
        # Check every row against the majorization conditions directly.
        assert np.max(np.cumsum(np.sort(ans)[:,::-1]-w[:,None]*self.mass,axis=1))<1.e-8
        assert np.abs(ans.sum(1)-w).sum()<1.e-8
        assert err<1.e-8
        p=-r.eqlin.marginals[-t:]
        p=p-p.min()
        val=float(np.sum(ans*y))
        upper=payoff(y,w,q,p,self.mass)
        # A constant price also gives the unconstrained oracle.
        assert abs(upper-val)<1.e-6,(upper,val,err)
        assert upper<=self.oracle+1.e-6 and abs(val+r.fun/self.scale)<1.e-8
        return dict(flow=val,upper=upper,oracle=self.oracle,residual=float(err),price=p.tolist(),
                    iterations=int(r.nit),arcs=int(len(r.x)))

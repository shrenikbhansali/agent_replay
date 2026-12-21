"""Decompose adjustment of a contextual agent into shared priorities, keyed memory and irreducible comparisons.

Each row gives one comparison: score(selected)-score(other) needs to increase by at least h.
A sparse signed matrix supports arbitrary feature maps. The graph tests use one +1 and one -1.
"""
from dataclasses import dataclass
from scipy.sparse import coo_matrix,csr_matrix,hstack,vstack,eye,diags
from scipy.optimize import linprog
import numpy as np
import warnings,os
from scipy.optimize import OptimizeWarning
def lift(pos,neg,n):
    assert len(pos)==len(neg)
    m=len(pos)
    return coo_matrix((np.tile([1.,-1.],m),
          (np.repeat(np.arange(m),2),np.stack((pos,neg),1).ravel())),shape=(m,n)).tocsr()
def basis(matrix):
    a=csr_matrix(matrix,dtype=np.float64)
    a.eliminate_zeros()
    out,inv=np.unique(a.indices,return_inverse=True)
    return csr_matrix((a.data,inv,a.indptr),shape=(a.shape[0],len(out))),out
def one(idx,n):
    return coo_matrix((np.ones(len(idx)),(np.arange(len(idx)),idx)),shape=(len(idx),n)).tocsr()
def route(a,keys):
    rows=np.repeat(keys,np.diff(a.indptr))
    assert len(rows)==len(a.data) and np.min(keys)>=0
    idx=a.indices+rows.astype(np.int64)*a.shape[1]
    return csr_matrix((a.data,idx,a.indptr),shape=(a.shape[0],(int(max(keys))+1)*a.shape[1]))
def highs(c,A,limits,bounds):
    # Prevent per-process CPU oversubscription on a shared node.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',OptimizeWarning)
        res=linprog(c,A_ub=A,b_ub=limits,bounds=bounds,method='highs-ds',
                    options={'threads':1,'parallel':False,'presolve':True})
    return res
@dataclass
class Fit:
    value:float
    shared:np.ndarray
    memory:np.ndarray
    flow:np.ndarray
    slack:np.ndarray
    dual:float
    cost_shared:float
    cost_local:float
    imbalance:np.ndarray
    max_violation:float
    def compensate(self,k):return self.shared+self.memory[k]
def adjust(a,h,case,keys,B,weights=None,price=0,read=0,R=np.inf,upper=None,radius=False):
    """Per-case slack is a maximum over exchanges. B is the bound per keyed coordinate.

    price/read are absolute-value penalties on all shared/keyed values. R bounds global priority.
    Set radius=True with unconstrained B for the least uniform memory amplitude and no slack.
    """
    a=csr_matrix(a,dtype=np.float64);a.eliminate_zeros()
    h=np.asarray(h,float);case=np.array(case,int);keys=np.array(keys,int)
    assert h.ndim==case.ndim==keys.ndim==1
    assert a.shape[0]==len(h)==len(case)and len(case)>0 and case.max()<len(keys)
    assert np.isfinite(h).all() and np.isfinite(a.data).all()
    assert min(case)>=0 and min(keys)>=0 and B>=0 and R>=0 and price>=0 and read>=0
    n=len(keys);dimension=a.shape[1];nr=int(keys.max())+1
    weights=np.ones(n)if weights is None else np.asarray(weights,float)
    assert weights.shape==(n,)and np.isfinite(weights).all()and np.min(weights)>0
    if radius:assert price==read==0 and np.isinf(R)and np.isinf(B)
    b,bi=basis(a)
    m=route(a,keys[case])
    if B==0:
        d=csr_matrix((len(h),0));mi=np.array([],int)
    else:
        d,mi=basis(m)
    nb,nm=len(bi),len(mi)
    w=hstack([b,d],format='csr')
    nw=nb+nm
    caps=np.r_[np.full(nb,R),np.full(nm,B)]
    costs=np.r_[np.full(nb,price),np.full(nm,read)]
    # Avoid degeneracy due to u+ - u- unless the L1 epigraph is actually needed.
    if radius:
        q=eye(nw,format='csr')[nb:,:]
        J=csr_matrix(-np.ones((nm,1)))
        A=vstack([hstack([-w,csr_matrix((len(h),1))]),
                  hstack([q,J]),hstack([-q,J])],format='csr')
        obj=np.r_[np.zeros(nw),1.]
        bounds=[(None,None)]*nw+[(0,None)]
        f=highs(obj,A,np.r_[-h,np.zeros(2*nm)],bounds)
        if f.status==2:return np.inf,None
        assert f.success,f.message
        u=f.x[:nw];y=-f.ineqlin.marginals[:len(h)]
        assert np.max(np.abs(b.T@y),initial=0)<1e-6 and np.abs(d.T@y).sum()<=1+1e-6
        assert np.isclose(h@y,f.fun,atol=1e-7)and (w@u-h>=-1e-6).all()
        return float(f.fun),y
    caps_case=np.full(n,np.inf)if upper is None else np.broadcast_to(upper,(n,)).copy()
    assert (caps_case>=0).all()
    oper=one(case,n)
    if np.any(costs):
        # Simultaneous positive and negative copies could be removed without changing any constraint.
        A=hstack([-w,w,-oper],format='csr');obj=np.r_[costs,costs,weights]
        bounds=np.column_stack((np.zeros(2*nw+n),np.r_[caps,caps,caps_case]))
    else:
        A=hstack([-w,-oper],format='csr');obj=np.r_[np.zeros(nw),weights]
        bounds=np.column_stack((np.r_[-caps,np.zeros(n)],np.r_[caps,caps_case]))
    f=highs(obj,A,-h,bounds)
    if f.status==2:raise ValueError('Infeasible slack bounds')
    assert f.success,f.message
    u=f.x[:nw].copy()
    if np.any(costs):u-=f.x[nw:2*nw]
    slack=f.x[-n:];y=-f.ineqlin.marginals
    assert len(y)==len(h)and np.min(y)>=-1.e-7
    violations=np.maximum(0,h-w@u-slack[case])
    assert max(violations)<1e-6
    assert np.allclose(f.fun,weights@slack+costs@np.abs(u))
    def excess(vals,free,cap):
        gap=np.maximum(0,vals-free)
        assert gap[~np.isfinite(cap)].sum()<1.e-6
        finite=np.isfinite(cap)
        return gap[finite]@cap[finite]
    imb=w.T@y
    charge=excess(np.abs(imb),costs,caps)+excess(oper.T@y,weights,caps_case)
    dual=h@y-charge
    assert np.allclose(dual,f.fun,rtol=1e-7,atol=1e-6),(dual,f.fun)
    bg=np.zeros(dimension);bg[bi]=u[:nb]
    mem=np.zeros(nr*dimension);mem[mi]=u[nb:]
    return Fit(f.fun,bg,mem.reshape(nr,dimension),y,slack,dual,price*np.abs(bg).sum(),
               read*np.abs(mem).sum(),a.T@y,max(violations))
def collapse(pos,neg,h,case,keys,dimension,B,**kw):
    a=lift(pos,neg,dimension)
    return adjust(a,h,case,keys,B,**kw)

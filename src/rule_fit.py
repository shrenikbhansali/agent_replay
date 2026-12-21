"""Fit a shared program of score modifiers and per-experience corrections to accepted actions."""
from dataclasses import dataclass
import numpy as np
from archive_fit import Factor,Result,lse,norm2
from agent_signals import Problems
from scipy.optimize import minimize
from scipy.sparse import csr_matrix,issparse
@dataclass
class RuleFit:
    external:Result
    program:np.ndarray
    # Probability vector used for scoring potential edits (equivalently the optimal dual at convergence).
    correlation:np.ndarray
    # Exact singular derivative of the objective at zero for each missing rule, for diagnostics.
    threshold:float
    raw:np.ndarray
    corrected:np.ndarray
    stats:dict
    def issue(self,names):
        assert len(names)==len(self.program)
        return {k:float(w)for k,w in zip(names,self.program)if abs(w)>1.e-9}
def prox(x,t):return np.sign(x)*np.maximum(np.abs(x)-t,0.)
def fit(f,gaps,A,R=.25,price=.005,M=4.,H=0.,tau=.3,tol=1.e-11,maxiter=1100,epsilon=.0004):
    """The price is a fraction of the number of requests, not of the number of exchanges."""
    assert min(price,H,M,R)>=0 and tau>0 and np.isfinite([price,R,M,H,tau]).all()
    assert len(gaps)==len(f.pos)==A.shape[0] and len(gaps)>0
    n=f.n
    d=A.shape[1]
    cost=n*price
    use=R>0 and d>0
    if not use:
        z=f.solve(gaps,H,M,tau,tol=tol)
        return RuleFit(z,np.zeros(d),A.T@z.flow,cost,gaps,gaps-f.contrasts(z.read(f.K)),
                    dict(**z.stats,edits=0,R=R,price=price,cost=cost,penalty=0.,weight=0.,kkt=0.))
    a=A if issparse(A)else np.ascontiguousarray(A,dtype=np.float64)
    block=f.num if H else 0
    start=block+(f.sz if M else 0)
    sh,sm=H**.5,M**.5
    grouped=cost>0.
    # Diagonal preconditioner for repeated dense columns. Memory coordinates use their own factors.
    freq=np.asarray(a.power(2).sum(axis=0)).ravel()if issparse(a)else np.einsum('ij,ij->j',a,a)
    scale=1./np.sqrt(1/R+freq*(n/len(gaps))*.1/tau)
    width=start+(2 if grouped else 1)*d
    bounds=[(None,None)]*start+[(0.,None)]*(2*d)if grouped else None
    def evaluate(x,full=False):
        v=np.zeros(f.sz)
        if H:v+=sh*x[:block][f.reindex]
        if M:v+=sm*f.forward(x[block:start])
        if grouped:
            p=x[start:start+d]*scale;q=x[start+d:]*scale
            w=p-q
            penalty=cost*(p.sum()+q.sum())
        else:
            w=x[start:]*scale
            penalty=0.
        fitv=v[f.pos]-v[f.neg]+a@w
        loss,flow=lse(gaps-fitv,f.p.cases,n,tau)
        signed=f.align(flow)
        grad=x.copy()
        if H:grad[:block]-=sh*np.bincount(f.reindex,signed,minlength=block)
        if M:grad[block:start]-=sm*f.backward(signed)
        obs=a.T@flow
        dm=w/R-obs
        grad[start:start+d]=scale*(dm+cost)
        if grouped:grad[start+d:]=scale*(cost-dm)
        val=loss+.5*norm2(x[:start])+.5*norm2(w)/R+penalty
        if full:return w,obs,signed,flow,fitv,loss,val
        return val,grad
    result=minimize(evaluate,np.zeros(width),method='L-BFGS-B',jac=True,bounds=bounds,
                    options={'ftol':tol,'gtol':tol**.6,'maxiter':maxiter,'maxls':80,'maxcor':14})
    w,obs,signed,flow,fitv,loss,val=evaluate(result.x,True)
    v=f.vector(signed)
    assert np.allclose(v.sum(axis=1),0.,atol=1.e-8)
    shared=H*v.sum(axis=0)
    ss=H*norm2(v.sum(axis=0))
    mem=M*(f.K@v)
    mm=float(np.sum(mem*v))
    implied=f.contrasts(shared+mem)+a@w
    alt=R*prox(obs,cost)
    dual=loss+float(fitv@flow)-.5*(ss+mm+norm2(alt)/R)
    # Keep the primal rule coefficients, including exact zeros. Rebuild memory and priorities from flow.
    correction=gaps-implied
    penalty=cost*np.abs(w).sum()+.5*norm2(w)/R
    replay=lse(correction,f.p.cases,n,tau)[0]+.5*(ss+mm)+penalty
    error=float(max(abs(implied-fitv)))
    relative=(max(val,replay)-dual)/max(1.,val)
    if not result.success and relative>1e-6:
        raise ValueError((result.message,result.nit,width,relative))
    assert -1.e-7<=relative<epsilon,(relative,val,replay,dual,result.nit,width)
    assert -1.e-7<=(val-dual)/max(val,1.) and -1.e-7<=(replay-dual)/max(val,1.)
    assert max(np.bincount(f.p.cases,flow))<=1.+1.e-8 and flow.min()>=0.
    stats=dict(H=H,M=M,temp=tau,func='lse',n=n,narc=len(gaps),mass=float(flow.sum()),
              support=int(sum(np.bincount(f.p.cases,flow,minlength=n)>1e-6)),nnz=int(np.count_nonzero(abs(v)>1e-6)),
              prim=val/n,dual=dual/n,gap=(val-dual)/n,replay=replay/n,err=error,
              hilbert=mm/n,shared=ss/n,steps=int(result.nit),R=R,price=price,cost=cost,edits=int(sum(abs(w)>1.e-9)),
              penalty=penalty/n,weight=float(np.abs(w).sum()),kkt=float(np.max(np.abs(w-alt))))
    return RuleFit(Result(H,M,shared,v,flow,stats),w,obs,cost,gaps,correction,stats)
def test():
    rng=np.random.default_rng(285)
    count=0;maxerr=0.
    for n in (6,9,15,34):
        K=rng.normal(size=(n,7));K=K@K.T/7
        cases=np.repeat(np.arange(n),rng.integers(0,12,n))
        i=rng.integers(0,8,len(cases));j=(i+rng.integers(1,8,len(i)))%8
        p=Problems('plain',8,list(range(n)),[None]*len(i),cases,i,j)
        f=Factor(p,K);A=rng.normal(size=(len(i),13))
        A[:,1]=0.;A[:,2]=A[:,3]
        gaps=rng.normal(size=len(i))+.35
        probe=rng.normal(size=len(i))
        for M,H in ((0.,0.),(4.,0.),(0.,1.),(4.,1.)):
            skip=fit(f,gaps,A,0.,0.,M,H)
            for c in [0.,.01,.15,100.]:
                st=dict(R=.25,price=c,M=M,H=H)
                z=fit(f,gaps,A,**st)
                sparse=fit(f,gaps,csr_matrix(A),**st)
                assert np.allclose(sparse.stats['prim'],z.stats['prim'],atol=2e-7)
                if c==100.:assert abs(skip.stats['prim']-z.stats['prim'])<1.e-7 and z.stats['edits']==0
                step=1.e-4
                left,right=[fit(f,gaps+v*step*probe,A,tol=1.e-13,**st).stats['prim']for v in [-1,1]]
                deriv=(right-left)/(2*step)
                err=abs(probe@z.external.flow/n-deriv)
                assert err<1.e-4,err
                maxerr=max(err,maxerr)
                active=np.flatnonzero(abs(z.program)>1e-8)
                if len(active):
                    sub=fit(f,gaps,A[:,active],**st)
                    assert abs(sub.stats['prim']-z.stats['prim'])<2.e-7
                assert z.stats['prim']<=skip.stats['prim']+2.e-7
                count+=1
    print('verified rule fit, smooth envelope, inactive rules, sparse implementation',count,'max error',maxerr,flush=True)
if __name__=='__main__':test()

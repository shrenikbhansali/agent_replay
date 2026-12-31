"""Transport via separate ranking columns per prompt and a price warm start."""
import numpy as np
from scipy.optimize import linprog,minimize
from scipy import sparse
from rank2.flow import payoff
from rank2.flow_price import column
from rank2.mt_eval import rank_matrix

def solve(y,w,k,policy,*,limit=150,tol=2.e-7):
    n,t=y.shape
    assert policy.shape==y.shape and w.shape==(n,) and min(w)>0 and abs(w.sum()-1)<1.e-10
    mass=rank_matrix(t)[k-1]
    q=w@policy
    avg=float(w@(policy*y).sum(1))
    oracle=float(w@(np.sort(y,axis=1)[:,::-1]@mass))
    unit=max(np.ptp(y,axis=1).max(),1.)
    z=(y-y.mean(1,keepdims=True))/unit
    def dual(x):
        g,f,_=column(z,w,x,mass)
        return f+x@(q-g),q-g
    # Use this only for selecting a starting set. An optimizer status for
    # the nonsmooth objective is never used to claim optimality.
    base=minimize(dual,np.zeros(t),jac=True,method='BFGS',options={'maxiter':300,'gtol':1.e-9}).x
    assert np.isfinite(base).all()
    tags=np.arange(n)
    cols=policy.copy()
    value=np.sum((z-base)*cols,axis=1)
    scale=n*20.
    rhs=scale*np.r_[w,q]
    pad=sparse.vstack([sparse.csr_matrix((n,2*t)),sparse.hstack([sparse.eye(t),-sparse.eye(t)])])
    # L1 slack penalty gives a local box around the warm start. Expand
    # until equality is feasible without slack, keeping all generated columns.
    radius=1.e-5
    p=base
    witness=np.zeros(t);best=oracle
    for i in range(limit):
        _,_,h=column(z,w,p,mass)
        if not i:take=np.arange(n)
        else:
            gain=np.sum(h*(z-p),axis=1)+r.eqlin.marginals[:n]
            take=np.flatnonzero(gain>2.e-11)
            if not len(take):
                radius*=10.
                if radius>10*(t+1):
                    raise RuntimeError(('residual at price boundary',n,k,t,err,best-low))
        tags=np.r_[tags,take]
        cols=np.vstack((cols,h[take]))
        value=np.r_[value,np.sum(h[take]*(z[take]-base),axis=1)]
        j=len(tags)
        rows=sparse.csr_matrix((np.ones(j),(tags,np.arange(j))),shape=(n,j))
        mat=sparse.hstack((sparse.vstack((rows,sparse.csr_matrix(cols.T))),pad),format='csc')
        cost=np.r_[-value,np.full(2*t,radius)]
        for method in ['highs-ds','highs-ipm']:
            r=linprog(cost,A_eq=mat,b_eq=rhs,method=method,options=dict(presolve=False,
                       primal_feasibility_tolerance=1.e-9,dual_feasibility_tolerance=1.e-9,
                       ipm_optimality_tolerance=1.e-10))
            if r.success:break
        assert r.success,(n,t,k,i,r.message)
        p=base-r.eqlin.marginals[-t:]
        price=(p-p.min())*unit
        u=payoff(y,w,q,price,mass)
        if u<best:best=u;witness=price.copy()
        b=np.maximum(0,r.x[:j])/scale
        f=np.zeros_like(y,dtype=float)
        np.add.at(f,tags,b[:,None]*cols)
        assert f.sum(1).min()>0
        f/=f.sum(1,keepdims=True)
        err=float(abs(w@f-q).sum())
        low=float(w@(y*f).sum(1))
        if abs(best-low)<=tol and err<=1.e-9:break
    else:raise RuntimeError(('row columns limit',n,t,k,err,best-low))
    assert f.min()>-1.e-10 and abs(f.sum(1)-1).max()<1.e-10
    assert np.max(np.cumsum(np.sort(f,axis=1)[:,::-1]-mass,axis=1))<=1.e-9
    assert best>=max(avg,w@y@q)-1.e-6 and abs(best-low)<1.e-6 and err<1.e-8
    return dict(flow=low,upper=best,oracle=oracle,residual=err,price=witness.tolist(),
                iterations=i+1,support=int((b>0).sum()),grade=avg,mix=float(w@y@q),
                method='per-row columns',radius=float(radius))

def test():
    from rank2.flow import direct
    from rank2.menu import weights
    rng=np.random.default_rng(328)
    errors=[]
    for t in (3,4,5,7):
        for n in [3,6]:
            for case in [0,1]:
                y=rng.uniform(0,100,(n,t)) if not case else rng.integers(0,5,(n,t)).astype(float)
                w=rng.dirichlet(np.ones(n))
                p=weights(rng.integers(0,4,(n,t,1)),list(range(1,t+1)))[:,:,0]
                for k in range(1,t+1):
                    a=solve(y,w,k,p[:,:,k-1])
                    true=direct(y,w,w@p[:,:,k-1],k)
                    errors.append(max(abs(true-a['flow']),abs(true-a['upper'])))
    assert max(errors)<1.e-6
    print('PASS',len(errors),max(errors))

if __name__=='__main__':test()

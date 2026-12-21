"""Small, independent primal and Gaussian lower-design optimizations.
Numerical checks in double precision, not formal risk certificates.
"""
import itertools, math, time,sys
import numpy as np
import cvxpy as cp
import stats_io as io

def frames(kind,n,d,seed=120120):
    rng=np.random.default_rng([seed,n,d])
    if kind=='coordinate':u=np.eye(n,d)
    elif kind=='simplex':
        assert n>=d+1
        u=np.zeros((n,d));u[:d,:]=np.eye(d);u[d,:]=-1
    elif kind=='flat':
        j=np.arange(n)*2*np.pi/n
        cols=[np.ones(n)]if d%2 else []
        for i in range(1,d//2+1):cols.extend([np.sin(i*j),np.cos(i*j)])
        u=np.column_stack(cols)
    elif kind=='block':
        u=np.eye(d)[np.arange(n)%d]
    elif kind=='normal':u=rng.standard_normal((n,d))
    elif kind=='needle':
        u=rng.standard_normal((n,d));u[0]=-16*np.arange(1,d+1)
    elif kind=='affine':
        u=rng.standard_normal((n,d));u[:,0]=1.
    elif kind=='etf':
        assert n==6 and d==3
        a=(1+math.sqrt(5))/2
        u=np.array([[0,1,a],[0,1,-a],[1,a,0],[1,-a,0],[a,0,1],[-a,0,1]])
    else:raise ValueError(kind)
    Q=np.linalg.qr(u,mode='complete')[0]
    return Q[:,:d],Q[:,d:]

def kernel(U,V,q):
    n,d=U.shape;r=n-d;items=[]
    for j in itertools.combinations(range(n),q):
        x=U[list(j)];a=V[list(j)]
        u,s,w=np.linalg.svd(a,full_matrices=True)
        if s[-1]<1e-10:continue
        B=-x.T@(u/s)@w[:q]
        N=w[q:].T
        assert np.max(abs(B@a.T+x.T))<1e-8 and np.max(abs(N.T@a.T),initial=0)<1e-8
        items.append((j,B,N,np.prod(s)**2/math.comb(r,q)))
    assert abs(sum(w for _,_,_,w in items)-1)<1e-9
    return items

def solve(prob):
    for solver,options in [('CLARABEL',dict(tol_gap_abs=1e-9,tol_gap_rel=1e-9,
                         tol_feas=1e-9,max_iter=300)),('SCS',dict(eps=2e-7,max_iters=80000))]:
        try:
            prob.solve(solver=solver,verbose=False,**options)
            if prob.status in ('optimal','optimal_inaccurate'):return prob.solver_stats.solver_name,prob.status
        except cp.error.SolverError as e:print('solver',solver,e,flush=True)
    raise RuntimeError('No conic solution')

def upper(items,W,unbiased):
    d,r=items[0][1].shape;h=items[0][2].shape[1]
    k=len(items)
    p=cp.Variable(k,nonneg=True)
    obj=cp.Variable(nonneg=True)
    constraints=[cp.sum(p)==1]
    risks=[];bs=[];free=[]
    for i,(_,B,N,w) in enumerate(items):
        b=p[i]*B
        if h:
            G=cp.Variable((d,h));b=b+G@N.T
            free.append(G)
        C=cp.Variable((r,r),symmetric=True)
        v=W@b
        constraints.append(cp.bmat([[p[i]*np.eye(d),v],[v.T,C]])>>0)
        bs.append(b);risks.append(C)
    constraints.append(obj*np.eye(r)-sum(risks)>>0)
    if unbiased:constraints.append(sum(bs)==0)
    prog=cp.Problem(cp.Minimize(obj),constraints)
    solver,status=solve(prog)
    # Repair any tiny infeasibilities before measuring the resulting risk.
    # Zero-mean correction via updates in the free nullspaces, or a
    # projection of the weights onto affine constraints at h=0.
    p0=np.array([w for _,_,_,w in items])
    pp=np.maximum(0,p.value);pp/=pp.sum()
    fixed=np.stack([b for _,b,_,_ in items])
    if h:
        N=np.stack([z for _,_,z,_ in items])
        pp=(1-1e-8)*pp+1e-8*p0
        G=np.stack([g.value for g in free])
        G[p.value<1e-9]=0.
        G*=1-1.e-8
        b=pp[:,None,None]*fixed+G@N.transpose(0,2,1)
        if unbiased:
            Y=np.sum(pp[:,None,None]*(N@N.transpose(0,2,1)),axis=0)
            D=b.sum(0)@np.linalg.inv(Y)
            b-=pp[:,None,None]*(D@N@N.transpose(0,2,1))
    else:
        if unbiased:
            Z=np.vstack([np.ones(k),fixed.reshape(k,-1).T])
            c=np.r_[1,np.zeros(d*r)]
            pp+=np.linalg.lstsq(Z,c-Z@pp,rcond=1.e-10)[0]
            neg=np.max(-pp/p0)
            if neg>=0:pp=(pp+(neg+1.e-12)*p0)/(1+neg+1.e-12)
        b=pp[:,None,None]*fixed
    assert min(pp)>=0 and abs(sum(pp)-1)<1e-7
    bias=np.linalg.norm(b.sum(0))
    if unbiased:assert bias<1e-6,bias
    mm=W@b
    risk=sum(v.T@v/t for v,t in zip(mm,pp)if t>0)
    top=float(np.linalg.eigvalsh(risk)[-1])
    return dict(primal=float(obj.value),p_status=status,p_solver=solver,bias=bias,
                max_risk=top,active=int(sum(pp>1e-6)))

def lower(items,W,unbiased):
    d,r=items[0][1].shape;h=items[0][2].shape[1]
    T=cp.Variable((r,r),symmetric=True)
    Lambda=cp.Variable((d,r)) if unbiased else np.zeros((d,r))
    objective=cp.Variable()
    cons=[T>>0,cp.trace(T)==1.]
    for _,B,N,_ in items:
        D=W@B
        val=cp.trace((D.T@D)@T)+2*cp.sum(cp.multiply(Lambda,D))
        if h:
            C=cp.Variable((d,d),symmetric=True)
            right=(D@T+Lambda)@N
            cons.append(cp.bmat([[N.T@T@N,right.T],[right,C]])>>0)
            val=val-cp.trace(C)
        cons.append(val>=objective)
    prob=cp.Problem(cp.Maximize(objective),cons)
    solver,status=solve(prob)
    # Strictly positive definite perturbation, evaluate every Bayes term.
    lam=Lambda.value if unbiased else Lambda
    t=T.value
    gap=max(1.e-8,1.e-8-np.linalg.eigvalsh(t)[0])
    t+=gap*np.eye(r);a=t.trace();lam=lam/a;t=t/a
    vals=[]
    for j,B,N,_ in items:
        D=W@B
        value=np.trace((D.T@D)@t)+2*np.sum(lam*D)
        if h:
            c=(D@t+lam)@N
            value-=np.trace(c@np.linalg.solve(N.T@t@N,c.T))
        vals.append(value)
    return dict(dual=float(objective.value),d_status=status,d_solver=solver,
        bayes=float(min(vals)),shift=float(np.linalg.norm(lam)),purity=float((t*t).sum()))

def experiment(kind,n,d,s,loss='identity',seed=120120):
    t0=time.monotonic()
    U,V=frames(kind,n,d,seed)
    W=np.eye(d) if loss=='identity'else np.diag(np.geomspace(1.,0.1,d))
    L=W.T@W
    q=n-s;r=n-d
    items=kernel(U,V,q)
    base=sum(w*b.T@L@b for _,b,_,w in items)
    assert np.linalg.norm(sum(w*b for _,b,_,w in items))<1.e-8
    trace=base.trace()
    vol=np.linalg.eigvalsh(base)[-1]
    bound=np.trace(L)*q/(r*(s-d+1))
    isotropic=min(float(np.trace(b.T@L@b))/r for _,b,_,_ in items)
    assert trace/r<=bound+1e-8
    core=dict(kind=kind,n=n,d=d,s=s,loss=loss,seed=seed,sets=len(items),
            bound=bound,volume=vol,volume_ratio=vol/bound,
            average=trace/r,isotropic=isotropic)
    out=[]
    for unbiased in [False,True]:
        a=upper(items,W,unbiased);b=lower(items,W,unbiased)
        gap=a['max_risk']-b['bayes']
        scale=max(1.,bound)
        assert -2.e-6*scale<=gap and b['bayes']<=bound+1e-6*scale,(core,a,b)
        rec=dict(**core,unbiased=int(unbiased),**a,**b,gap=gap,elapsed=time.monotonic()-t0)
        out.append(rec)
        print(kind,n,d,s,loss,unbiased, *(round(x,9) for x in (bound,vol,b['bayes'],a['max_risk'],gap)),flush=True)
    assert out[1]['max_risk']>=out[0]['bayes']-1.e-6
    return out

def main(part):
    rows=[]
    grid=[(5,1,3),(5,2,2),(5,2,3),(5,2,4),(6,2,3),(6,3,4),(6,3,5),(7,3,5),(8,3,5),(8,4,6)]
    if part<7:
        kind=['coordinate','block','normal','affine','needle','flat','simplex'][part]
        for n,d,s in grid:rows+=experiment(kind,n,d,s)
    elif part==7:
        for kind in ['block','normal','affine','needle','flat']:
            for n,d,s in [(6,2,3),(6,3,4),(7,3,5)]:rows+=experiment(kind,n,d,s,'anisotropic')
        for s in range(3,6):rows+=experiment('etf',6,3,s)
    else:raise ValueError(part)
    io.write(f'linear/sdp{part}.csv',rows)
if __name__=='__main__':main(int(sys.argv[1]))

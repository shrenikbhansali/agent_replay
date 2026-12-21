"""Local sharp constants by primal and dual second-order cone formulations.

m denotes the expected distribution of first symbols in one type, never
the realized transcript. Use the cone environment. Numerical experiments
check solver accuracy independently from the analytic proofs.
"""
import numpy as np
import math
import cvxpy as cp
import menu
from scipy.optimize import linprog


def star(k,complete=False,limit=None):
    q=2*k+1
    support=np.ones((q,q),bool)
    support[-1,-1]=complete
    i,j=np.where(support)
    ordinary=np.where(np.logical_and(i<2*k,j<2*k)&(i//2==j//2))[0]
    f=np.zeros((len(i),k))
    f[ordinary,i[ordinary]//2]=np.where(i[ordinary]==j[ordinary],1.,-1.)
    t=menu.Kind(menu.pair_channel(support),f)
    d=1/(2*k-1)
    p=np.r_[np.full(2*k,d/2),(k-1)*d]
    if limit is not None:
        assert 0<limit<1
        p=np.r_[np.full(2*k,(1+limit)/(4*k)),(1-limit)/2]
    return t,np.tile(p,2)/2


def solve(prob,tol=3e-9,verbose=False):
    prob.solve(solver='CLARABEL',tol_gap_abs=tol,tol_feas=tol,tol_gap_rel=tol,max_iter=350,
               verbose=verbose)
    if prob.status not in ('optimal','optimal_inaccurate'):
        raise ArithmeticError(prob.status)
    return prob.value


def perspective_cubes(A,H,P,m):
    """Energy variable E >= H**2/P, for case x objective tables."""
    E=cp.Variable(H.shape)
    t=cp.reshape(E+P,(E.size,),order='F')
    con=cp.SOC(t,cp.vstack([cp.reshape(2*H,(E.size,),order='F'),
                             cp.reshape(E-P,(E.size,),order='F')]),axis=0)
    return E,[P>=0,con,A@cp.sum(E,axis=1)<=m]


def dual(types,w,ms,fixed=None,common=False,x=None):
    """Compute Q(m). With fixed shared laws compute G(nu). With common and fixed x compute C(m;x)."""
    k=types[0].k
    if common and fixed is None:
        assert x is not None
    if x is not None:
        assert np.isclose(np.linalg.norm(x),1) and np.all(np.asarray(x)>=0.)
        # A zero-weight perspective has exactly zero numerator. Removing
        # it avoids estimating an O(sqrt(tolerance)) term at the cone apex.
        x=np.asarray(x)
        if np.any(x==0):
            mask=x>0
            reduced=[menu.Kind(t.A,t.f[:,mask]) for t in types]
            sol,coeff,small=dual(reduced,w,ms,fixed,common,x[mask])
            def embed(V):
                out=np.zeros((len(V),k))
                out[:,mask]=V
                return out
            return sol,x*x,[tuple(map(embed,group)) for group in small]
        lam=cp.Constant(np.array(x)**2)
        cons=[]
    else:
        lam=cp.Variable(k)
        cons=[lam>=0,cp.sum(lam)==1]
    value=0.
    store=[]
    for i,(u,t,m) in enumerate(zip(w,types,ms)):
        A=t.A
        H=cp.Variable(t.f.shape)
        cons.append(A@H==0)
        if fixed is not None:
            nu=np.asarray(fixed[i])
            assert np.allclose(A@nu,m)
            if np.any(nu==0):cons.append(H[nu==0,:]==0)
            P=nu[:,None]@cp.reshape(lam,(1,k),order='F')
        elif common:
            nu=cp.Variable(A.shape[1])
            cons.extend([nu>=0,A@nu==m])
            P=cp.reshape(nu,(len(t.f),1),order='F')@np.array(x)[None,:]**2
        else:
            P=cp.Variable(t.f.shape)
            cons.append(A@P==m[:,None]@cp.reshape(lam,(1,k),order='F'))
        E,c=perspective_cubes(A,H,P,m)
        cons+=c
        value+=u*cp.sum(cp.multiply(H,t.f))
        store.append((P,H,E))
    sol=solve(cp.Problem(cp.Maximize(value),cons))
    a=np.array(lam.value)
    assert abs(sum(a)-1)<5e-7 and np.min(a)>=-2e-7
    out=[]
    for t,m,(P,H,E) in zip(types,ms,store):
        p,z,e=P.value,H.value,E.value
        A=t.A
        assert np.max(abs(A@z))<2e-6 and np.max(abs(A@p-np.outer(m,a)))<2e-6
        assert np.min(p)>-2e-6 and np.min(e)>-2e-6 and np.max(A@e.sum(1)-m)<2e-6
        assert np.min(p*e-z*z)>-2e-6
        out.append((p,z,e))
    return sol,a,out


def oracle(types,w,ms,nu,floor=1e-7):
    """Fixed latent-law design for all coordinates, the primal for G."""
    c=0;terms=[0.]*types[0].k;constraints=[];solver=[]
    for u,t,m,p in zip(w,types,ms,nu):
        A=t.A
        assert np.allclose(A@p,m)
        z=cp.Variable(len(m));h=cp.Variable((len(m),t.k))
        rho=A.T@z
        r=t.f-A.T@h
        c+=u*(m@z)
        constraints+=[z>=floor]
        s=cp.Variable(t.f.shape)
        for j in range(t.k):
            constraints.append(cp.SOC(rho+s[:,j],cp.vstack([2*r[:,j],rho-s[:,j]]),axis=0))
            terms[j]+=u*(p@s[:,j])
        solver.append((z,h))
    constraints+=[c==1]
    obj=cp.max(cp.hstack(terms))
    val=solve(cp.Problem(cp.Minimize(obj),constraints))
    moment=0.;cost=0.;ret=[]
    for u,t,m,p,(z,h) in zip(w,types,ms,nu,solver):
        rates=np.maximum(z.value,floor)
        r=t.f-t.A.T@h.value
        cost+=u*(m@rates)
        moment+=u*((p/(t.A.T@rates))@r**2)
        ret.append((rates,h.value))
    return math.sqrt(max(val,0.)),np.sqrt(moment*cost),ret


def fixed_X(t,m,x):
    """Independent primal for common laws under a specified metric mixture."""
    a=t.A;L=len(m);x=np.asarray(x)
    z=cp.Variable(L);h=cp.Variable((L,t.k));b=cp.Variable(L)
    r=t.f*x-a.T@h
    rho=a.T@z;slack=a.T@b
    constraints=[z>=1e-7,m@z==1,cp.SOC(rho+slack,cp.hstack([2*r,cp.reshape(rho-slack,(len(t.f),1),order='F')]),axis=1)]
    val=solve(cp.Problem(cp.Minimize(m@b),constraints))
    return np.sqrt(max(0.,val))


class Common:
    """Support function of the possible common-law dual payoffs, parameterized by x.

    Optional fixed law for the oracle. This problem is reusable during a
    deterministic grid or branch-and-bound search over supported directions.
    """
    def __init__(self,t,m,nu=None):
        A=t.A;k=t.k
        s=len(t.f)
        self.A=A
        self.t=t
        self.m=m
        self.nu=nu
        y=cp.Variable(t.f.shape)
        d=cp.Variable(s)
        x=cp.Parameter(k)
        cons=[A@y==0,A@d<=m]
        if nu is None:
            p=cp.Variable(s)
            cons.extend([A@p==m,p>=0])
        else:
            assert np.allclose(A@nu,m)
            p=cp.Constant(nu)
        con=cp.SOC(p+d,cp.hstack([2*y,cp.reshape(p-d,(s,1),order='F')]),axis=1)
        cons.append(con)
        self.x=x
        self.y=y
        self.p=p
        self.d=d
        self.prob=cp.Problem(cp.Maximize(x@cp.sum(cp.multiply(y,t.f),axis=0)),cons)
        assert self.prob.is_dcp(dpp=True)

    def __call__(self,x,tol=3e-9):
        self.x.value=x
        v=solve(self.prob,tol=tol)
        y=self.y.value;p=self.p.value;d=self.d.value
        A=self.A;m=self.m
        assert np.max(abs(A@p-m))<1e-6 and np.max(abs(A@y))<1e-6
        assert np.max(np.sum(y*y,1)-p*d)<1e-6 and np.max(A@d-m)<1e-6
        return max(0.,v)


def envelope(points,u,v):
    """Geometric upper between endpoint values of a sublinear objective on an arc."""
    delta=(v-u)
    a,b=points[u],points[v]
    # g(x(theta)) <= a sin(v-theta)/sin(v-u) + b sin(theta-u)/sin(v-u)
    s,c=math.sin(delta),math.cos(delta)
    if a<=b*c or b<=a*c:return max(a,b)
    return math.hypot(a,(b-a*c)/s)


def max_two(f,tolerance=2e-6,initial=8,limit=1024):
    """Sublinear interpolation bound. Up to cone solver error if f is numerical."""
    def val(u):
        x=np.array([math.cos(u),math.sin(u)])
        x[x<1e-14]=0.
        return float(f(x))
    pts={t:val(t) for t in np.linspace(0.,math.pi/2,initial+1)}
    while len(pts)<limit:
        s=sorted(pts)
        upper,u,v=max((envelope(pts,u,v),u,v) for u,v in zip(s,s[1:]))
        if upper<=max(pts.values())+tolerance:break
        if v-u<1e-10:break
        a=(u+v)*.5
        pts[a]=val(a)
    s=sorted(pts)
    upper=max(envelope(pts,u,v) for u,v in zip(s,s[1:]))
    theta=max(pts,key=pts.get)
    return dict(lower=pts[theta],upper=upper,x=np.array([math.cos(theta),math.sin(theta)]),
             calls=len(pts),angles=np.array(s),values=np.array([pts[t] for t in s]))


def reachable(t,m):
    """Drop impossible states when an observed symbol has exactly zero probability."""
    valid=m>0
    use=(t.A[~valid].sum(0)==0)
    a=t.A[valid][:,use]
    assert np.all(a.sum(0)>0) and np.all(a.sum(1)>0)
    return menu.Kind(a,t.f[use]),m[valid],use,valid


def check_star(k):
    t,m=star(k)
    d=1/(2*k-1)
    p=menu.batch_at([t],[1.],[m])
    q=np.sqrt(p['value'])
    dualQ=dual([t],[1.],[m])[0]
    check=menu.verify_batch([t],[1.],[m],p)
    assert abs(q-math.sqrt(k)*d)<3e-6 and abs(q-dualQ)<2e-6
    c=Common(t,m)
    for x in [np.ones(k)/np.sqrt(k),np.eye(k)[0],np.sqrt(np.random.default_rng(k).dirichlet(np.ones(k)))]:
        v=c(x)
        assert v<=d+2e-6,(v,d)
        assert abs(v-fixed_X(t,m,x))<8e-6
        assert abs(v-dual([t],[1.],[m],common=True,x=x)[0])<8e-6
    assert abs(c(np.eye(k)[0])-d)<2e-6
    print('star',k,'d',d,'Q',q,'Qdual',dualQ,'label price',(q/d)**2)
    # Completing the absent corner permits filling every diagonal block simultaneously.
    t2,m=star(k,True)
    A=menu.batch_at([t2],[1.],[m])
    cost=math.sqrt(A['value'])
    cf=Common(t2,m)(np.ones(k)/np.sqrt(k))
    assert abs(cost-math.sqrt(k)*d)<3e-6 and abs(cf-cost)<3e-6
    print('filled',k,'C(x uniform)',cf,'Q',cost,'label price',(cost/cf)**2)
    return d,q,dualQ,cf,cost


def random_checks():
    rng=np.random.default_rng(934337)
    for k in (1,2,3):
        for idx in range(3):
            types=[];ms=[];laws=[]
            for j in range(2):
                A=rng.dirichlet(np.ones(4),size=8).T if idx else menu.pair_channel(np.ones((2,3),bool))
                f=rng.normal(size=(A.shape[1],k))
                p=rng.dirichlet(np.ones(len(f)))
                laws.append(p);m=A@p;ms.append(m)
                types.append(menu.Kind(A,f))
            w=np.array([.35,.65])
            Q,_,_=dual(types,w,ms)
            b=menu.batch_at(types,w,ms)
            moment=menu.verify_batch(types,w,ms,b,tol=5e-5)
            assert abs(math.sqrt(b['value'])-Q)<7e-6
            G,lam,_=dual(types,w,ms,fixed=laws)
            v,vs,_=oracle(types,w,ms,laws,floor=3e-6)
            assert abs(v-G)<2e-5 and abs(max(vs)-v)<5e-5
            vv=sum(a*Common(t,m,p)(np.sqrt(np.maximum(lam,0))) for a,t,m,p in zip(w,types,ms,laws))
            assert abs(vv-G)<8e-6
            x=np.sqrt(rng.dirichlet(np.ones(k)))
            c=[Common(t,m) for t,m in zip(types,ms)]
            q=sum(a*r(x) for a,r in zip(w,c))
            check=dual(types,w,ms,common=True,x=x)[0]
            assert abs(q-check)<2e-6
            if k==2:
                mx=max_two(lambda x:sum(a*r(x) for a,r in zip(w,c)))
                assert mx['upper']<=Q+5e-6 and mx['lower']>=G-5e-6
                assert Q/mx['lower']<=math.sqrt(k)+1e-5
            print('random',k,idx,'G',G,'C(x)',q,'Q',Q,'ok')


if __name__=='__main__':
    for k in (2,3,4,6,8):check_star(k)
    random_checks()

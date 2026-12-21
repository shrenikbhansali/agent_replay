"""Finite-alphabet proportional budget design by independent primal and dual SOCPs.

Risks here are squared coefficients on the n scale of notes/45. Cone programs
are numerical diagnostics. See fraction.py for rational binary certificates.
"""
from stats_io import *
import cvxpy as cp
from scipy.optimize import linprog
from local_game import solve
from menu import Kind,pair_channel
import math


def sq(x,y,scale=1.):
    """Elementwise t >= x²/y with the closed zero convention."""
    assert x.shape==y.shape
    t=cp.Variable(x.shape)
    def flat(z):return cp.reshape(z,(x.size,),order='F')
    return t,cp.SOC(flat(y+scale**2*t),cp.vstack([flat(2*scale*x),flat(scale**2*t-y)]),axis=0)


def restrict(types,fixed):
    """For a known law, zero-mass states drop from the information calculation.
    Primal estimates may be extended to missing states using the positive rates.
    """
    if fixed is None:return types,fixed
    return [Kind(t.A[:,p>0],t.f[p>0]) for t,p in zip(types,fixed)],[p[p>0] for p in fixed]


def model_term(kind,p,q,return_scores=False):
    """Direct information calculation for strictly positive rates (no cone)."""
    A,f=kind.A,kind.f
    assert np.min(q)>0 and np.max(q)<=1
    m=A@p
    rho=A.T@q
    post=np.divide(A*p,m[:,None],out=np.zeros_like(A),where=m[:,None]>0)
    T=np.diag(rho)+(A.T*(1-q))@post
    z=np.linalg.solve(T,f)
    h=post@z
    assert np.allclose(rho[:,None]*z+A.T@((1-q)[:,None]*h),f)
    assert np.allclose(p*(T.T),p[:,None]*T)
    risk=np.sum(p[:,None]*f*(z-f),axis=0)
    assert np.min(risk)>-1e-8
    if return_scores:return risk,h,z
    return risk


def risk_table(kind,q,b):
    """Per-state variance under given rates and b=(1-q)h, with 0<q<1."""
    A=kind.A
    assert q.min()>0 and q.max()<1
    d=kind.f-A.T@b
    table=A.T@(b*b/(1-q)[:,None])+d*d/(A.T@q)[:,None]-kind.f**2
    assert table.min()>-5e-9
    return table.clip(0.)


def worst(A,m,V):
    vals=[]
    for z in V.T:
        fit=linprog(-z,A_eq=A,b_eq=m,bounds=(0.,None),method='highs')
        assert fit.success
        vals.append(-fit.fun)
    return np.array(vals)


class Primal:
    """One q is shared by every metric in the requested menu.

    Use common=True for the support evaluated at a specified nonnegative
    unit direction x. Use fixed for the known-law oracle G. The default is Q.
    """
    def __init__(self,types,w,ms,alpha,common=False,fixed=None,floor=1e-7):
        types,fixed=restrict(types,fixed)
        self.types=types;self.w=np.asarray(w);self.ms=ms;self.alpha=alpha;self.floor=floor
        self.common=common;self.fixed=fixed
        assert np.isclose(self.w.sum(),1.) and np.min(self.w)>0 and len(types)==len(w)==len(ms)
        assert floor>=0 and floor<alpha<1-floor
        k=types[0].k
        width=1 if common else k
        self.x=cp.Parameter(k,nonneg=True) if common else cp.Constant(np.ones(k))
        self.l=cp.Parameter(k,nonneg=True) if common else cp.Constant(np.ones(k))
        total=0
        cost=0
        cons=[]
        self.spec=[]
        for i,(t,m,u) in enumerate(zip(types,ms,w)):
            A=t.A;L,S=A.shape
            assert t.k==k and np.all(m>0) and np.isclose(sum(m),1.)
            q=cp.Variable(L)
            b=cp.Variable((L,k))
            ones=np.ones((1,k))
            cols=lambda v:cp.reshape(v,(v.size,1),order='F')@ones
            uh,c1=sq(b,cols(1-q))
            ff=cp.multiply(t.f,self.x[None,:])
            f2=cp.multiply(t.f**2,self.l[None,:])
            v,c2=sq(ff-A.T@b,cols(A.T@q))
            var=A.T@uh+v-f2
            if common:var=cp.reshape(cp.sum(var,axis=1),(S,1),order='F')
            if fixed is None:
                psi=cp.Variable((L,width))
                cons.append(A.T@psi>=var)
                total+=u*(m@psi)
            else:
                p=fixed[i]
                assert min(p)>=0 and np.allclose(A@p,m)
                total+=u*(p@var)
            cons.extend([q>=floor,q<=1-floor,c1,c2])
            cost+=u*(m@q)
            self.spec.append((q,b))
        self.ceiling=cp.Variable()
        self.worst=total<=self.ceiling
        self.prob=cp.Problem(cp.Minimize(self.ceiling),cons+[cost<=alpha,self.worst])
        assert self.prob.is_dcp(dpp=True)

    def __call__(self,x=None,full=False,tol=1e-9):
        if self.common:
            x=np.asarray(x)
            assert np.isclose(x@x,1.) and x.min()>=0.
            self.x.value=x
            self.l.value=x*x
        else:assert x is None
        val=solve(self.prob,tol)
        if not full:return max(val,0.)
        pars=[]
        assert self.floor>0
        for q,b in self.spec:pars.append((np.clip(q.value,self.floor,1-self.floor),b.value.copy()))
        cost=sum(u*(m@q) for u,m,(q,b) in zip(self.w,self.ms,pars))
        if cost>self.alpha:
            # Mix toward interior in the event of less than requested accuracy.
            factor=(self.alpha-self.floor)/(cost-self.floor)
            pars=[(self.floor+(q-self.floor)*factor,b) for q,b in pars]
        post=0.;cost=0.
        for i,(u,m,t,(q,b)) in enumerate(zip(self.w,self.ms,self.types,pars)):
            cost+=u*(m@q)
            actual=Kind(t.A,t.f*self.x.value)
            v=risk_table(actual,q,b)
            if self.common:v=v.sum(1,keepdims=True)
            post+=u*(worst(t.A,m,v) if self.fixed is None else self.fixed[i]@v)
        assert cost<=self.alpha+1e-9
        return dict(sq=max(val,0.),cost=cost,actual=post,qb=pars,mixture=np.array(self.worst.dual_value))


def dual(types,w,ms,alpha,x=None,fixed=None,tol=1e-9):
    """Information dual via the support of the capacity-constrained review rates."""
    types,fixed=restrict(types,fixed)
    k=types[0].k
    common=x is not None
    cons=[]
    if common:
        x=np.asarray(x)
        if np.any(x==0):
            keep=x>0
            return dual([Kind(t.A,t.f[:,keep]) for t in types],w,ms,alpha,x[keep],fixed,tol)
        lam=cp.Constant(x*x)
    else:
        lam=cp.Variable(k)
        cons+=[lam>=0,cp.sum(lam)==1]
    price=cp.Variable(nonneg=True)
    score=-alpha*price
    data=[]
    for i,(t,u,m) in enumerate(zip(types,w,ms)):
        A=t.A
        den=m[:,None]@cp.reshape(lam,(1,k),order='F')
        if fixed is not None:
            P=fixed[i][:,None]@cp.reshape(lam,(1,k),order='F')
        elif common:
            p=cp.Variable(len(t.f))
            cons+=[p>=0,A@p==m]
            P=cp.reshape(p,(len(t.f),1),order='F')@(x*x)[None,:]
        else:
            P=cp.Variable(t.f.shape)
            cons+=[P>=0,A@P==den]
        U=cp.Variable(t.f.shape)
        E,c1=sq(U,P,alpha);D,c2=sq(A@U,den,alpha**.5)
        cons.extend([c1,c2])
        gain=cp.sum(A@E-D,axis=1)
        score+=u*(cp.sum(cp.multiply(2*t.f,U)-cp.multiply(t.f**2,P))-cp.sum(D)-cp.sum(cp.pos(gain-price*m)))
        data.append((P,U,E,D))
    value=solve(cp.Problem(cp.Maximize(score),cons),tol)
    lam=np.array(lam.value)
    assert lam.min()>-1e-6 and abs(sum(lam)-1.)<1e-6
    out=[]
    for (P,U,E,D),t,m in zip(data,types,ms):
        p,v,e,d=[a.value for a in (P,U,E,D)]
        assert np.max(abs(t.A@p-np.outer(m,lam)))<1e-6
        viol=min(np.min(p*e-v*v),np.min(d*np.outer(m,lam)-(t.A@v)**2))
        assert viol>-2e-6,(alpha,viol,np.max(e),np.max(d),lam)
        out.append((p,v,e,d))
    return dict(sq=max(0.,value),mixture=lam,proof=out)


def two_search(types,w,ms,alpha,rtol=1e-4,atol=5e-7,maxeval=384,guess=None):
    """Adaptive angular cover. Upper bound has additional numerical cone error."""
    import heapq
    assert types[0].k==2
    # Subtract per-type constant midpoints. Then all uncentered reference
    # second moments are bounded by the squared half-range.
    types=[Kind(t.A,t.f-(t.f.min(0)+t.f.max(0))/2) for t in types]
    center=max(sum(u*np.max(t.f**2,0) for t,u in zip(types,w)))
    opt=Primal(types,w,ms,alpha,common=True)
    scores={}
    def test(theta):
        if theta in scores:return scores[theta]
        x=np.array([math.cos(theta),math.sin(theta)])
        x[x<1e-13]=0
        scores[theta]=opt(x)
        return scores[theta]
    def upper(a,b):
        return max(test(a),test(b))+(max(test(a),test(b))+center)*math.tan((b-a)*.5)**2
    pts=list(np.linspace(0,math.pi/2,9))
    if guess is not None and 1e-5<guess<1-1e-5:pts.append(math.acos(math.sqrt(guess)))
    pts=sorted(set(pts))
    heap=[(-upper(a,b),a,b) for a,b in zip(pts,pts[1:])]
    heapq.heapify(heap)
    while len(scores)<maxeval and -heap[0][0]>(1+rtol)*max(scores.values())+atol:
        _,a,b=heapq.heappop(heap)
        mid=.5*(a+b)
        for lo,hi in [(a,mid),(mid,b)]:heapq.heappush(heap,(-upper(lo,hi),lo,hi))
    theta=max(scores,key=scores.get)
    x=np.array([math.cos(theta),math.sin(theta)])
    x[x<1e-13]=0.
    pr=opt(x,full=True)
    check=dual(types,w,ms,alpha,x=x)
    vals=[pr['sq'],max(pr['actual']),check['sq'],scores[theta]]
    if np.ptp(vals)>5e-5*max(1.,max(vals)):raise ArithmeticError(('common',vals))
    return dict(sq=scores[theta],upper=-heap[0][0],lam=x[0]**2,n_eval=len(scores),
                check=check['sq'],actual=max(pr['actual']))


def evaluate(types,w,ms,alpha,laws=None,with_search=True):
    p=Primal(types,w,ms,alpha)(full=True)
    d=dual(types,w,ms,alpha)
    def row(name,p,d):
        vals=[p['sq'],d['sq'],max(p['actual'])]
        if np.ptp(vals)>5e-5*max(1.,max(vals)):raise ArithmeticError((name,alpha,vals))
        return {name+'_sq':p['sq'],name+'_lower':d['sq'],name+'_upper':max(p['actual']),
                name+'_lam0':d['mixture'][0]}
    old_max=float(np.max(p['actual']))
    if (old_max-p['sq']>2e-5*max(1.,old_max)) and all(t.nullity<=1 for t in types):
        from fraction_polish import postcheck
        p=postcheck(p,types,w,ms)
        print('robust score refit, same rates, initial maximum',old_max,'new',max(p['actual']))
    scale=1.
    if (max(p['actual'])-d['sq']>3e-5*max(1.,d['sq'])) and all(t.nullity<=1 for t in types):
        # Condition the equivalent cone by scaling all scores then restore units.
        from fraction_polish import postcheck
        scale=.1
        ts=[Kind(t.A,t.f*scale) for t in types]
        temp=Primal(ts,w,ms,alpha)(full=True,tol=1e-10)
        p['qb']=[(q,b/scale) for q,b in temp['qb']]
        p=postcheck(p,types,w,ms)
        print('equivalent rate problem at scale',scale,'actual',max(p['actual']),'dual',d['sq'])
        assert abs(temp['sq']/scale**2-p['sq'])<3e-5*max(1.,p['sq'])
    out=row('Q',p,d)
    out.update(Q_raw_post=old_max,Q_recondition=scale)
    if laws is not None:
        g=Primal(types,w,ms,alpha,fixed=laws)(full=True)
        h=dual(types,w,ms,alpha,fixed=laws)
        from fraction_grad import cut
        # At very small or rare strata, tiny errors in b can be amplified by division
        # by a tiny review rate. Re-optimize b at every candidate q analytically.
        # Use a separately parameterized tangent program to bracket G.
        ts,ps=restrict(types,laws)
        up,down,it,qhat=cut(ts,w,ms,alpha,ps,g['qb'])
        assert up-down<5e-5*max(1.,up),(up,down,it)
        assert abs(h['sq']-up)<5e-5*max(1.,up),(h['sq'],up,down,it)
        out.update(G_sq=up,G_lower=down,G_upper=up,G_lam0=h['mixture'][0],G_cuts=it,
                   G_dual=h['sq'],G_raw_primal=g['sq'],G_raw_post=np.max(g['actual']))
    if with_search:
        c=two_search(types,w,ms,alpha,guess=d['mixture'][0])
        assert c['sq']<p['sq']+1e-5
        if laws is not None:assert g['sq']<=c['upper']+1e-5
        out.update(C_sq=c['sq'],C_upper=c['upper'],C_actual=c['actual'],C_lower=c['check'],
                   C_lam0=c['lam'],C_eval=c['n_eval'])
    return out

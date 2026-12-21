"""313. First-order credit to old neural comparisons through a new program and episodic fit."""
from dataclasses import dataclass
import time,math,numpy as np
from agent_signals import Problems
from archive_fit import Factor,lse
from successor import Spec,fit_pair
from scipy.linalg import solve_triangular,cho_factor,cho_solve
from types import SimpleNamespace
def contrast(f,z):return z[f.pos]-z[f.neg]
def weight(f,spec):return f.p.within()**spec.exponent/spec.tau
def maxabs(v):return float(np.max(abs(v),initial=0.))
def local(s,f):
    # Evaluate the actual primal including its memory coefficients, without the dual reconstruction.
    p=s.spec
    if not p.M:return s.code_gap
    v=math.sqrt(p.M)*f.forward(s.state[:f.sz])
    return s.code_gap+contrast(f,v)
def face(s,f,A):
    assert s.view=='portable'and s.spec.gate=='fixed'
    if not s.spec.R:return np.zeros(A.shape[1],bool)
    if not s.spec.price:return np.ones(A.shape[1],bool)
    return abs(s.coef)>1.e-8
def rates(f,a,p):
    # Hessian of the logsumexp call surrogate as a matrix-free operator.
    if not p.charge:return lambda x:np.zeros_like(x)
    t=2*p.floor+p.kappa+p.premium-a
    c=p.charge*f.n/(p.kappa*f.sz*p.smooth)
    ix=np.r_[f.pos,f.neg]
    _,v=lse(np.r_[t,t],ix,f.sz,p.smooth)
    left,right=np.split(v,2)
    def mul(x):
        u=x*left;w=x*right
        total=np.bincount(f.pos,u,minlength=f.sz)+np.bincount(f.neg,w,minlength=f.sz)
        return c*(u+w-left*total[f.pos]-right*total[f.neg])
    return mul
class Jacobian:
    """Work in whitened memory and rule coordinates. Absolute-value penalty handled on the chosen active face."""
    def __init__(self,f,A,t,s,weights=None):
        p=s.spec
        mask=face(s,f,A)
        self.cols=mask;self.g=p.R**.5
        self.A=np.ascontiguousarray(self.g*A[:,mask])
        self.f=f;self.alpha=s.alpha
        self.d=mask.sum().item()
        self.k=f.sz if p.M else 0
        self.n=self.d+self.k
        self.s=p.M**.5
        self.issued=s
        x=local(s,f)
        self.rate=rates(f,x,p)
        c=weight(f,p)
        r=p.r-p.floor*contrast(f,t)
        self.local_h=r-x;self.port_h=r-s.code_gap
        self.u=c*(self.local_h>0.)
        self.v=s.alpha*c*(self.port_h>0.)
        if weights is not None:self.u,self.v=weights
        self.near=int(np.sum(abs(self.local_h)<.0001)+int(bool(s.alpha))*np.sum(abs(self.port_h)<.0001))
        self.prec=None;self.iv=None
    def parts(self,x):
        w=self.A@x[self.k:]
        return (w+contrast(self.f,self.s*self.f.forward(x[:self.k])) if self.k else w),w
    def both(self,a,b):
        at=self.A.T@(a+b)
        if not self.k:return at
        return np.r_[self.s*self.f.backward(self.f.align(a)),at]
    def mv(self,x):
        a,b=self.parts(x)
        return x+self.both(self.u*a+self.rate(a),self.v*b)
    def grad(self,x):
        a,b=self.parts(x)
        return -(self.u*a+self.v*b)
    def init(self):
        f=self.f
        if self.k:
            w=np.bincount(f.pos,self.u,minlength=self.k)+np.bincount(f.neg,self.u,minlength=self.k)
            # Positive Jacobi estimate, ignoring off-diagonal and price terms.
            self.iv=1./(1.+self.s**2*f.K.diagonal()[f.cases]*w)
        if self.d:
            h=np.eye(self.d)+self.A.T@((self.u+self.v)[:,None]*self.A)
            self.prec=cho_factor(h,lower=True,check_finite=False)
    def precondition(self,x):
        out=x.copy()
        if self.k:out[:self.k]*=self.iv
        if self.d:out[self.k:]=cho_solve(self.prec,x[self.k:],check_finite=False)
        return out
    def solve(self,b,tol=1.e-8,limit=550):
        if not self.n or maxabs(b)==0:return np.zeros_like(b),0,0.
        self.init()
        nrm=np.linalg.norm(b)
        r=b.copy();p=self.precondition(r)
        x=np.zeros_like(b)
        mag=r@p
        for i in range(1,limit+1):
            z=self.mv(p)
            den=float(z@p)
            assert den>0 and np.isfinite(den)
            h=mag/den
            x+=h*p;r-=h*z
            rel=np.linalg.norm(r)/nrm
            if rel<=tol:break
            t=self.precondition(r)
            new=r@t
            p=t+(new/mag)*p;mag=new
        rel=float(np.linalg.norm(b-self.mv(x))/nrm)
        assert rel<max(.0005,tol*10.),(i,rel,self.n)
        return x,i,rel
    def jvp(self,delta,**kw):
        rhs=self.both(self.u*delta,self.v*delta)
        x,i,rel=self.solve(-rhs,**kw)
        a,b=self.parts(x)
        return delta+a,delta+b,x,i,rel
class Read:
    """Transport support memory to a new query at its legal tool or action index."""
    def __init__(self,J,q,Aq,K):
        self.j=J;self.q=q;self.K=K
        self.A=np.ascontiguousarray(J.g*Aq[:,J.cols])
        f=J.f
        assert f.d==q.d and K.shape==(q.n,f.n)
        self.blocks=[]
        shared=set(q.sids)
        for a,(ix,L)in zip(f.sids,f.byaction):
            if a in shared:
                js=np.flatnonzero(q.ids==a)
                mat=K[np.ix_(q.cases[js],f.cases[ix])]
                self.blocks.append((js,ix,L,mat))
    def mv(self,x):
        J=self.j
        z=self.A@x[J.k:]
        if J.k:
            y=np.zeros(self.q.sz)
            for js,ix,L,mat in self.blocks:
                y[js]=mat@solve_triangular(L,x[ix],lower=True,trans='T',check_finite=False)
            z+=J.s*contrast(self.q,y)
        return z
    def transpose(self,u):
        J=self.j
        w=self.A.T@u
        if not J.k:return w
        z=self.q.align(u)
        v=np.zeros(J.k)
        for js,ix,L,mat in self.blocks:
            v[ix]=solve_triangular(L,mat.T@z[js],lower=True,check_finite=False)
        return np.r_[J.s*v,w]
    def now(self,Aq):
        J=self.j;s=J.issued
        p=s.spec
        w=Aq@s.coef
        if J.k:
            # Whitened support coefficients can be large at nearly duplicate addresses.
            mem=self.mv(np.r_[s.state[:J.k],np.zeros(J.d)])
            return w+mem
        return w
    def adjoint(self,u,**kw):
        g,it,err=self.j.solve(self.transpose(u),**kw)
        v=self.j.grad(g)
        return v,g,it,err
def response(f,A,t,s,q,Aq,tq,K,tol=3.e-7,loss='square',margin=None):
    tic=time.monotonic()
    p=s.spec
    J=Jacobian(f,A,t,s)
    cross=Read(J,q,Aq,K)
    now=cross.now(Aq)
    gap=p.floor*contrast(q,tq)+now
    r=p.r if margin is None else margin
    h=r-gap;c=weight(q,p)
    if loss=='square':
        u=c*np.maximum(h,0.)
        value=.5*np.maximum(h,0.)@u
    elif loss=='logit':
        u=c/(1.+np.exp(np.clip(-4.*h,-200.,200.)))
        value=c@np.logaddexp(0.,4.*h)/4.
    else:raise KeyError(loss)
    v,g,it,err=cross.adjoint(u,tol=tol)
    info=dict(iterations=it,residual=err,teacher_rows=len(v),target_rows=len(u),n=J.n,free=J.d,near=J.near,
          loss=float(value),direct=float(u.sum()),active=int((u>1.e-9).sum()),
          assist=float(np.maximum(v,0.).sum()),oppose=float(np.maximum(-v,0.).sum()),seconds=time.monotonic()-tic)
    return SimpleNamespace(weight=v,direct=u,loss=float(value),info=info,linear=J,read=cross,g=g,gap=gap)
def independent(f,A,t,s,q,Aq,tq,K):
    # Alternative form using the dual memory from the primal optimality condition.
    v=Aq@s.coef+q.contrasts(s.spec.M*K@s.mem)
    h=np.maximum(s.spec.r-v-s.spec.floor*contrast(q,tq),0.)
    return float(.5*weight(q,s.spec)@(h*h))
def mini(rng,n):
    dim=4
    m=rng.integers(1,3,n)
    c=np.repeat(np.arange(n),m);neg=np.concatenate([np.arange(u)+2 for u in m])
    rows=Problems('small',4,list(range(n)),[None]*len(c),c,rng.integers(0,2,len(c)),neg)
    A=rng.normal(size=(len(c),dim))*.4
    return rows,A
def tests():
    rng=np.random.default_rng(313)
    st=time.monotonic()
    ntests=0;maxder=0.;maxledger=0.;maxt=0.;matvec=0;bound=0.;switched=0
    for i in range(64):
        ns=7+i%7;nq=5+i%5
        bs,A=mini(rng,ns);bq,Aq=mini(rng,nq)
        a=rng.normal(size=(ns+nq,5))
        a/=np.linalg.norm(a,axis=1)[:,None]
        K=(a@a.T)**2+.05*np.eye(ns+nq)
        f=Factor(bs,K[:ns,:ns]);q=Factor(bq,K[ns:,ns:]);V=K[ns:,:ns]
        t=rng.uniform(-.9,.9,f.sz);y=rng.uniform(-.9,.9,q.sz)
        dp=rng.normal(size=len(t));dq=rng.normal(size=len(y))
        p=Spec(gate='fixed',floor=(.2,.5)[i%2],premium=.5,charge=.11*(i//2%2),price=.002*(i//4%2),
             M=(.6,4.,.1,0.)[i//8%4],R=0. if i//32 and i//8%4!=3 else .3)
        alpha=[1.,0.,.2,2.][(i//2+i//8)%4]
        def run(t,y):
            s=fit_pair(f,A,t,p,alpha,tol=1.e-15,limit=2200)
            r=response(f,A,t,s,q,Aq,y,V,tol=1.e-12)
            return s,r
        s,r=run(t,y)
        v=independent(f,A,t,s,q,Aq,y,V)
        maxledger=max(maxledger,abs(v-r.loss))
        J=r.linear
        e=rng.normal(size=J.n);g=rng.normal(size=len(r.direct));T=r.read
        assert abs(T.mv(e)@g-e@T.transpose(g))<1.e-8
        k=rng.normal(size=len(r.weight))
        a1,b1,x,n,error=J.jvp(k,tol=1.e-12)
        Z,_=J.parts(x)
        c=np.sum((J.u+J.v)*(k*k))
        if c:bound=max(bound,float(np.linalg.norm(x)/math.sqrt(c)))
        assert abs(r.weight@k-r.direct@T.mv(x))<1.e-7
        literal=np.column_stack([J.mv(z)for z in np.eye(J.n)])
        assert maxabs(literal-literal.T)<1.e-9 and np.linalg.eigvalsh(literal)[0]>.999999
        matvec=max(matvec,maxabs(np.linalg.solve(literal,T.transpose(r.direct))-r.g))
        eps=2.e-4
        low,u=run(t-eps*dp,y-eps*dq)
        high,z=run(t+eps*dp,y+eps*dq)
        signs=lambda r: [r.linear.u>0,r.linear.v>0,r.linear.cols]
        if any(not np.array_equal(a,b)for a,b in zip(signs(u),signs(z))):
            switched+=1
            continue
        derivative=-p.floor*(r.direct@contrast(q,dq)+r.weight@contrast(f,dp))
        gap=abs(derivative-(z.loss-u.loss)/(2*eps))
        scaled=gap/max(1.,abs(derivative))
        maxt=max(maxt,float(gap));maxder=max(maxder,float(scaled));ntests+=1
        assert scaled<.003,(scaled,i)
    assert ntests>=58 and maxledger<.0001 and bound<.5001 and matvec<1.e-7
    print('checked',ntests,switched,maxledger,matvec,bound,maxt,maxder,round(time.monotonic()-st,2),flush=True)
if __name__=='__main__':tests()

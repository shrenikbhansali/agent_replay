"""298. A shared program and memory fit with a portable successor's teaching criterion."""
import numpy as np
from joint_fit import Spec,fit,Factor,Problems,gather,prox,bound_cost,norm2
from dataclasses import dataclass,replace
from scipy.optimize import minimize
from types import SimpleNamespace
from refit_cover import optimal

VIEWS={'portable':(1.,0.),'neural':(0.,0.),'duplicate':(1.,1.),'half':(1.,.5),'memory':(0.,1.)}
@dataclass
class Lesson:
    spec:Spec
    view:str
    alpha:float
    coef:np.ndarray
    amp:np.ndarray
    mem:np.ndarray
    code_gap:np.ndarray
    mem_gap:np.ndarray
    b:np.ndarray
    live:np.ndarray
    shadow:np.ndarray
    costs:np.ndarray
    gradient:np.ndarray
    stats:dict
    state:np.ndarray
    @property
    def d(self):return self.code_gap+self.mem_gap
    @property
    def portable(self):
        a,c=VIEWS[self.view]
        return a*self.code_gap+c*self.mem_gap
    @property
    def slope(self):return self.live+self.shadow
    def lower(self,f,t):
        h=self.spec.r-self.d
        if self.alpha:h=np.maximum(h,self.spec.r-self.portable)
        i,j=f.pos,f.neg
        return optimal(i,j,h+self.spec.floor*(t[j]-t[i]),self.b[i]*(1.+t[i]),self.b[j]*(1.-t[j]))

def fit_pair(f,A,t,p,alpha=.2,view='portable',start=None,tol=2.e-12,limit=900,debug=False):
    """One call can be used by both training views. Program contrasts A have accepted minus rejected sign."""
    p.check()
    assert p.gate=='fixed'and alpha>=0. and max(abs(t))<=1.
    pa,pm=VIEWS[view]
    n=f.n
    I,J=f.pos,f.neg
    b=np.full_like(t,p.floor,dtype=float)
    u=p.r+p.floor*(t[J]-t[I])
    c=f.p.within()**p.exponent/p.tau
    lam=p.price*n
    s=f.sz if p.M>0 else 0
    dim=A.shape[1]if p.R>0 else 0
    d=dim*int(lam>0)
    sm=p.M**.5
    scale=(np.einsum('i,ij,ij->j',c*(1.+alpha*pa**2),A,A)+1/p.R)**(-.5)if dim else None
    size=s+dim+d
    bounds=[(None,None)]*(s+dim-d)+[(0.,None)]*(2*d)
    def objective(x,finish=False):
        w=np.zeros(A.shape[1])if not dim else scale*(x[s:s+dim]-x[s+dim:]if d else x[s:])
        ma=sm*f.forward(x[:s])if s else np.zeros(f.sz)
        a=A@w
        m=ma[I]-ma[J]
        h=np.maximum(u-a-m,0.)
        hp=np.maximum(u-pa*a-pm*m,0.)
        z=c*h;q=(alpha*c)*hp
        main=.5*float(h@z);second=.5*float(hp@q)
        charge,l=bound_cost(f,a+m,b,p)
        votes=z+l
        alignment=f.align(votes+pm*q)
        obs=A.T@(votes+pa*q)
        grad=x.copy()
        xm=sm*f.backward(alignment)if s else np.zeros(0)
        if s:grad[:s]-=xm
        if dim:
            delta=w/p.R-obs
            grad[s:s+dim]=scale*(delta+lam)
            if d:grad[s+dim:]=scale*(lam-delta)
        penalty=.5*norm2(w)/p.R if dim else 0.
        if d:penalty+=lam*float(scale@(x[s:s+dim]+x[s+dim:]))
        value=main+second+charge+.5*norm2(x[:s])+penalty
        if not finish:return value,grad
        costmem=norm2(xm)
        dual=main+second+charge+float((votes+pa*q)@a+(votes+pm*q)@m)-.5*(costmem+p.R*norm2(prox(obs,lam)))
        new=sm*f.forward(xm)if s else ma
        displayed=new[I]-new[J]
        r1=np.maximum(u-a-displayed,0.)
        r2=np.maximum(u-pa*a-pm*displayed,0.)
        deployed=.5*float(c@(r1*r1+alpha*r2*r2))+bound_cost(f,a+displayed,b,p)[0]+.5*costmem
        if dim:deployed+=.5*norm2(w)/p.R+lam*np.abs(w).sum()
        gap=max(value,deployed)-dual
        rel=gap/max(1.,value)
        assert min(value,deployed)>=dual-1.e-8*max(value,1.),(value,deployed,dual,result.message)
        assert rel<.0004,(value,deployed,dual,result.nit,rel,result.message)
        # Use the nearly optimal primal for the neural derivative, and represent memory by its dual coefficients.
        mem=f.vector(alignment)
        signal=z+q
        dense=-p.floor*f.align(signal)
        main_grad=-p.floor*f.align(z)
        active=signal>1.e-8
        live=z>1.e-8
        merit=float(signal.sum())
        stats=dict(n=n,occurrences=f.sz,exchanges=len(u),alpha=alpha,view=view,gap=max(0.,gap),rel=rel,prim=value/n,dual=dual/n,
           replay=deployed/n,live_loss=main/n,transfer_loss=second/n,penalty=charge/n,steps=int(result.nit),
           mass=merit,local=float(z.sum()),private=float(q.sum()),active=int(active.sum()),fired=int(live.sum()),
           force=float(np.abs(dense).sum()),effective=merit**2/max(norm2(signal),1.e-22),
           nonzero=int(sum(abs(dense)>1.e-8)),native=int(sum(abs(main_grad)>1.e-8)),
           isolated=int(sum((abs(dense)>1.e-8)&(abs(main_grad)<=1.e-8))),
           records=int(sum(np.max(abs(p.M*mem),axis=1)>1.e-6)),edits=int(sum(abs(w)>1.e-9)),
           cost=float(l.sum()),crit=float(max(abs(displayed-m))),err=float(np.max(abs(p.R*prox(obs,lam)-w))))
        assert abs(stats['force']-2*p.floor*merit)<=max(1.,merit)*1.e-8
        return Lesson(p,view,alpha,w,np.array([]),mem,a,displayed,b,z,q,l,dense,stats,x.copy())
    x=np.zeros(size)if start is None else start.copy()
    if debug:return objective,x
    if size:
        result=minimize(objective,x,jac=True,bounds=bounds,method='L-BFGS-B',
          options={'ftol':tol,'gtol':tol**.6,'maxiter':limit,'maxls':70,'maxcor':14})
    else:result=SimpleNamespace(x=x,nit=0,message='constant')
    return objective(result.x,True)
def get_lesson(kernel,obs,p,alpha=.2,view='portable',**kw):
    return fit_pair(kernel.f,kernel.A,gather(kernel.coords,obs),p,alpha,view,**kw)
def train(meta,obs,p,alpha=.2,view='portable',**kw):
    return {k:get_lesson(f,obs,p,alpha,view,**kw)for k,f in meta.channels.items()}
def audit():
    rng=np.random.default_rng(298)
    count=0;max_primal=max_grad=max_gap=0.
    for n in (4,9,17):
        i=np.repeat(np.arange(n),rng.integers(1,6,n))
        m=len(i)
        f=Factor(Problems('small',8,list(range(n)),[None]*m,i,rng.integers(0,4,m),rng.integers(4,8,m)),np.eye(n))
        A=rng.normal(size=(m,9))
        A[:2]=0.
        t=rng.uniform(-.94,.94,f.sz)
        for view,alpha in [('portable',0.),('portable',.2),('neural',1.),('half',.5),('duplicate',1.)]:
            for R,M in ((.25,4.),(.25,0.),(0.,4.),(0.,0.)):
                p=Spec(gate='fixed',floor=.2,charge=.1,premium=.5,R=R,M=M)
                par=dict(p=p,view=view,alpha=alpha,tol=1.e-14)
                z=fit_pair(f,A,t,**par)
                eps=1.e-4;v=rng.normal(size=len(t))
                l,r=[fit_pair(f,A,t+j*eps*v,**par).stats['prim']for j in (-1,1)]
                e=abs((r-l)/(2*eps)-z.gradient@v/n)
                assert e<1.e-5
                max_grad=max(max_grad,e)
                max_gap=max(max_gap,z.stats['gap'])
                if not alpha:
                    b=fit(f,A,np.empty((f.sz,0)),t,p,tol=1.e-14)
                    diff=abs(b.stats['prim']-z.stats['prim'])
                    assert diff<=1.e-6
                    max_primal=max(max_primal,diff)
                if alpha and view in ('portable','neural'):
                    assert np.all(z.shadow[:2]>0.)
                count+=1
    # Unbounded pressure stops every lesson given a flexible live store, only the portable loss survives.
    n=10
    f=Factor(Problems('plain',2,list(range(n)),[None]*n,np.arange(n),np.arange(n)%2,1-np.arange(n)%2),np.eye(n))
    A=(2*(np.arange(n)%2)-1.)[:,None]
    t=rng.uniform(-.95,.95,f.sz)
    for alpha in (0.,1.):
        p=Spec(gate='fixed',floor=.2,charge=10.,premium=.5)
        z=fit_pair(f,A,t,p,alpha=alpha)
        assert z.stats['native']==0 and (z.stats['force']>0)==bool(alpha)
        assert np.min(z.d)>p.r+2*p.floor
        required,cover=z.lower(f,t)
        assert bool(required)==bool(alpha)
    print('verified',count,max_primal,max_grad,max_gap,'two saturation cases')
if __name__=='__main__':audit()


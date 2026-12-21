"""294. Convex joint fit of amplitude, sparse code and RKHS memory. No target labels outside approvals."""
import numpy as np
from dataclasses import dataclass,asdict
from rule_fit import prox
from archive_fit import norm2,lse,Factor
from agent_signals import Problems
from scipy.optimize import minimize
from refit_cover import optimal

@dataclass(frozen=True)
class Spec:
    floor:float=.04
    gate:str='local'
    init:float=.5
    gamma:float=.015
    M:float=4.
    R:float=.25
    price:float=.003
    r:float=.5
    tau:float=.3
    exponent:float=.5
    charge:float=.0
    premium:float=.0
    kappa:float=.35
    smooth:float=.06
    def check(self):
        assert min(self.gamma,self.floor,self.tau,self.kappa,self.smooth)>0
        assert min(self.init,self.M,self.R,self.price,self.r,self.exponent,self.charge,self.premium)>=0
        assert self.gate in ('local','flat','fixed')
        assert self.exponent<=1.
    def meta(self):return asdict(self)

def fields(block,mode,kind='local'):
    """Extra interpreter for a positive amplitude. No ID features, can transfer to other catalogs."""
    node=mode=='node'
    v=block.nodes if node else block.edges
    if kind=='fixed':return np.zeros((*v.shape[:-1],0))
    vals=[np.ones(v.shape[:-1])]
    if kind=='local':
        names=block.names(mode)
        # Contrasts condition the model's amplitude on evidence measured without the model.
        if node:
            keys=('name_stem.any','name_stem.leading','spec_stem.top','spec_stem.unique','lead_stem.phrase',
                  'type.sink','type.source','type.internal','type.multi')
        else:
            keys=('name_stem.two','spec_stem.two','spec_stem.best.forward','spec_stem.first.next',
                  'spec_stem.ends','spec_stem.starts','type.reverse','type.unique_parent','type.via')
        for key in keys:
            x=v[...,names.index(key)].astype(float)
            assert x.min()>=0. and x.max()<=1.
            vals.extend([x,1.-x])
    return np.stack(vals,axis=-1)
def coordinates(f):
    C=[None]*f.sz
    for (u,i,j),a,b in zip(f.p.pairs,f.pos,f.neg):
        assert C[a]in (None,(u,i))and C[b]in (None,(u,j))
        C[a]=(u,i);C[b]=(u,j)
    assert None not in C and set(f.pos).isdisjoint(f.neg)
    return C

def matrix(f,book,coords,kind):
    G={u:fields(book[u],f.p.mode,kind)for u in f.p.uids}
    return np.stack([G[u][i if f.p.mode=='node'else(i,j)]for u,(i,j)in coords])
def gather(coords,obs):
    return np.array([obs[u][i]for u,i in coords],float)

def bound_cost(f,d,b,p):
    """Returns λ C and the derivative wrt adverse arguments (summed over both endpoints)."""
    if p.charge==0.:return 0.,np.zeros_like(d)
    t=b[f.pos]+b[f.neg]+p.kappa+p.premium-d
    alpha=p.charge*f.n/(p.kappa*f.sz)
    # Positive and negative coordinates disjoint by target structure. All endpoints grouped at once.
    val,w=lse(np.concatenate((t,t)),np.concatenate((f.pos,f.neg)),f.sz,p.smooth)
    return alpha*val,alpha*(w[:len(t)]+w[len(t):])

@dataclass
class Fit:
    spec:Spec
    coef:np.ndarray
    amp:np.ndarray
    mem:np.ndarray
    slope:np.ndarray
    costs:np.ndarray
    d:np.ndarray
    b:np.ndarray
    h:np.ndarray
    norm:np.ndarray
    gradient:np.ndarray
    stats:dict
    state:np.ndarray
    def certificate(self,f,t,prices=None,tol=0.):
        return optimal(f.pos,f.neg,self.h,self.b[f.pos]*(1.+t[f.pos]),self.b[f.neg]*(1.-t[f.neg]),prices,tol=tol)
def fit(f,A,G,t,p=Spec(),active=None,start=None,tol=1.e-12,limit=900,debug=False):
    """A is the rule contrast matrix. G stores nonnegative features per endpoint. t is a bounded return."""
    p.check()
    n=f.n;I,J=f.pos,f.neg
    count=len(I)
    assert A.shape[0]==count and len(t)==len(G)==f.sz and np.max(np.abs(t))<=1.
    assert G.ndim==2 and (G>=0).all()
    if active is None:active=np.ones(count,bool)
    coeff=f.p.within()**p.exponent/p.tau*active
    L=p.price*n
    W=p.gamma*n
    use=p.R>0
    s=0 if p.M==0 else f.sz
    dim=A.shape[1]if use else 0
    split=bool(L and dim)
    g=s+dim*(1+int(split));width=g+G.shape[1]
    init=np.zeros(G.shape[1])
    if len(init):init[0]=p.init
    sm=p.M**.5
    # Diagonal scaling, also for the learned amplitudes.
    if use:
        md=(np.einsum('i,ij,ij->j',coeff,A,A)+1/p.R)**(-.5)
    else:md=np.zeros(0)
    dk=(np.einsum('i,ij,ij->j',np.bincount(I,coeff,minlength=f.sz)+np.bincount(J,coeff,minlength=f.sz),G,G)+W)**(-.5)
    bounds=[(None,None)]*(s+dim*int(not split))+[(0.,None)]*(width-s-dim*int(not split))
    def unpack(x):
        w=np.zeros(A.shape[1])
        if dim:
            w=md*x[s:s+dim]
            if split:w=w-md*x[s+dim:g]
        theta=dk*x[g:]
        v=sm*f.forward(x[:s])if s else np.zeros(f.sz)
        return w,theta,v
    def value(x,full=False):
        w,theta,v=unpack(x)
        d=v[I]-v[J]+A@w
        b=p.floor+G@theta
        z=b*t
        h=p.r-d+z[J]-z[I]
        err=np.maximum(h,0.)
        slope=coeff*err
        cost,cs=bound_cost(f,d,b,p)
        total=slope+cs
        signed=f.align(total)
        net=f.align(slope)
        amp=G.T@(t*net-(np.bincount(I,cs,minlength=f.sz)+np.bincount(J,cs,minlength=f.sz)))
        corr=A.T@total
        grad=x.copy()
        if s:grad[:s]-=sm*f.backward(signed)
        if dim:
            df=w/p.R-corr
            grad[s:s+dim]=md*(df+L)
            if split:grad[s+dim:g]=md*(L-df)
        grad[g:]=dk*(W*(theta-init)-amp)
        loss=.5*float(err@slope)
        value=loss+cost+.5*(norm2(x[:s])+W*norm2(theta-init))
        if use:value+=.5*norm2(w)/p.R
        if split:value+=L*(md@(x[s:s+dim]+x[s+dim:g]))
        if not full:return value,grad
        # Fenchel dual via the supporting plane of both data terms.
        alt=p.R*prox(corr,L)
        opt=np.maximum(0.,init+amp/W)
        mem=f.vector(signed)
        xmem=sm*f.backward(signed)if s else np.zeros(0)
        mdual=norm2(xmem)
        sharp=float(amp@opt-.5*W*norm2(opt-init))
        dual=loss+cost+float(total@d)+float(amp@theta)-.5*(mdual+p.R*norm2(prox(corr,L)))-sharp
        # Publish the memory as a vector of coefficients on approved examples.
        tv=sm*f.forward(xmem)if s else np.zeros(f.sz)
        displayed=tv[I]-tv[J]+A@w
        gaps=p.r-displayed+z[J]-z[I]
        penalty=.5*mdual+.5*W*norm2(theta-init)+L*np.abs(w).sum()
        if use:penalty+=.5*norm2(w)/p.R
        newcost=bound_cost(f,displayed,b,p)[0]
        replay=.5*float(coeff@np.maximum(gaps,0.)**2)+newcost+penalty
        delta=max(value,replay)-dual
        frac=delta/max(1.,value)
        assert min(value,replay)>=dual-max(1.e-6,abs(dual)*1.e-9),(value,replay,dual)
        assert frac<.0004,(loss,cost,value,replay,dual,result.nit,result.message)
        # Norm of the adverse affine form, for a conservative certificate for further omissions.
        norm=p.R*np.einsum('ij,ij->i',A,A)+2*p.M*f.K.diagonal()[f.p.cases]
        energy=G[I]+G[J]
        norm+=np.einsum('ij,ij->i',energy,energy)/W
        norm=np.sqrt(np.maximum(norm,0.))
        calls=(displayed<b[I]+b[J]+p.premium)
        density=len(set(I[calls])|set(J[calls]))/f.sz
        assert not p.charge or newcost+1.e-9>=p.charge*n*density
        stats=dict(prim=value/n,replay=replay/n,dual=dual/n,totalgap=max(0.,delta),relative=frac,
             maxdiff=float(max(abs(displayed-d))),maxcoef=float(np.max(abs(w-alt))),steps=int(result.nit),n=n,
             error=loss/n,charged=cost/n,density=density,weight=float(np.abs(w).sum()),gates=int(sum(theta>1.e-9)),
             edits=int(sum(abs(w)>1.e-9)),records=int(sum(np.max(abs(mem),axis=1)>1.e-6))if p.M else 0,
             live=int(sum(slope>0)),mass=float(slope.sum()),narc=count,bmin=float(b.min()),bavg=float(b.mean()),
             bmax=float(b.max()),bstd=float(b.std()),learned=float(norm2(theta)**.5))
        return Fit(p,w,theta,mem,slope,cs,displayed,b,gaps,norm,-b*net,stats,x.copy())
    x=np.zeros(width)
    if len(init):x[g:]=init/dk
    if start is not None:
        assert len(start)==width
        x=start.copy()
    if debug:return value,x,bounds
    if width:
        result=minimize(value,x,jac=True,bounds=bounds,method='L-BFGS-B',
            options={'ftol':tol,'gtol':tol**.6,'maxiter':limit,'maxls':80,'maxcor':16})
    else:
        from types import SimpleNamespace
        result=SimpleNamespace(x=x,nit=0,message='constant')
    return value(result.x,True)

def verify():
    rng=np.random.default_rng(294)
    trials=0;maximum=0.;maxgate=0.
    for n in (4,11,22):
        cases=np.repeat(np.arange(n),rng.integers(2,7,n))
        m=len(cases)
        K=rng.normal(size=(n,7));K=K@K.T/7.
        labels=rng.integers(0,3,m)
        pr=Problems('plain',8,list(range(n)),[None]*m,cases,labels,rng.integers(3,8,m))
        f=Factor(pr,K)
        A=rng.normal(size=(m,9))
        A[:,1]=0;A[:,3]=A[:,2]
        t=rng.uniform(-.92,.92,f.sz)
        G=rng.uniform(size=(f.sz,5));G[:,0]=1.
        for R,M in ((.25,4.),(0.,4.),(.25,0.),(0.,0.)):
            for charge in (0.,.08):
                for wide in (True,False):
                    p=Spec(R=R,M=M,charge=charge,gate='local'if wide else'fixed',price=.01)
                    V=G if wide else G[:,:0]
                    z=fit(f,A,V,t,p,tol=1.e-14)
                    assert z.stats['relative']<1.e-5
                    fun,x,b=fit(f,A,V,t,p,debug=True)
                    x=rng.uniform(.03,.2,len(x));j=rng.normal(size=len(x))
                    eps=1.e-5
                    finite=(fun(x+eps*j)[0]-fun(x-eps*j)[0])/(2*eps)
                    err=abs(finite-fun(x)[1]@j)
                    assert err<2.e-6,err
                    maxgate=max(maxgate,err)
                    step=1.e-4
                    v=rng.normal(size=len(t))
                    left,right=[fit(f,A,V,t+h*step*v,p,tol=1.e-14).stats['prim']for h in (-1,1)]
                    err=abs((right-left)/(2*step)-z.gradient@v/n)
                    assert err<3.e-5,err
                    maximum=max(maximum,err);trials+=1
    print('joint fit tests',trials,'parameter gradient',maxgate,'profile derivative',maximum,flush=True)
if __name__=='__main__':verify()


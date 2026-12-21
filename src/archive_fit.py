"""Validated smooth and quadratic max-margin corrections from a single archive of accepted decisions."""
import numpy as np
from dataclasses import dataclass
from agent_signals import represent,Problems
from scipy.optimize import minimize
from scipy.linalg import cholesky
from scipy.sparse import csr_matrix
def similarity(bs,known,tests):
    v,t=represent([bs[k].q for k in known],[bs[k].q for k in tests])
    return (v@v.T).toarray(), (t@v.T).toarray()
def groupmax(vals,cases,n,default=0.):
    out=np.full(n,default,dtype=float)
    np.maximum.at(out,cases,vals)
    return out
def lse(z,cases,n,tau):
    t=z/tau
    u=groupmax(t,cases,n)
    q=np.exp(t-u[cases])
    den=np.exp(-u)+np.bincount(cases,q,minlength=n)
    return float(tau*np.sum(u+np.log(den))),q/den[cases]
def quadratic(z,cases,n,tau):
    # max_{f>=0, sum<=1} f.z - (tau/2) ||f||^2
    t=z/tau
    f=np.maximum(t,0.)
    start=np.bincount(cases,f,minlength=n)
    over=np.flatnonzero(start>1)
    if len(over):
        assert (np.diff(cases)>=0).all()
        lens=np.bincount(cases,minlength=n)
        pos=lens.cumsum()-lens
        for k in np.unique(lens[over]):
            which=over[lens[over]==k]
            slot=pos[which,None]+np.arange(k)
            v=np.sort(t[slot])[:,::-1]
            s=(v.cumsum(1)-1)/np.arange(1,k+1)
            threshold=s.max(1)
            f[slot]=np.maximum(0.,t[slot]-threshold[:,None])
    return float(f@(z-.5*tau*f)),f
def norm2(v):return float(v.ravel()@v.ravel())
@dataclass
class Result:
    h:float
    m:float
    shared:np.ndarray
    residual:np.ndarray
    flow:np.ndarray
    stats:dict
    def read(self,k):
        assert k.ndim==2 and self.residual.shape[0]==k.shape[1]
        return self.shared+self.m*(k@self.residual)
    def memory(self,k):return self.m*(k@self.residual)
class Factor:
    """Factor only the principal submatrix used at each action, never the full comparison Gram."""
    def __init__(self,p,gram,stabilize=1.e-8):
        self.p=p
        n=len(p.uids)
        self.n=n;self.d=p.d
        assert gram.shape==(n,n)and np.allclose(gram.T,gram)and np.isfinite(gram).all()
        g=gram.copy()
        g.flat[::n+1]+=stabilize
        self.K=g
        # Work only on contexts actually involved in a comparison.
        all_ids=np.r_[n*p.pos+p.cases,n*p.neg+p.cases]
        coord,ix=np.unique(all_ids,return_inverse=True)
        self.pos,self.neg=np.split(ix,2)
        self.ids=coord//n;self.cases=coord%n
        assert not np.any(self.pos==self.neg)
        self.sz=len(coord)
        idx,amounts=np.unique(self.ids,return_counts=True)
        self.num=len(idx)
        self.sids=idx
        self.reindex=np.searchsorted(idx,self.ids)
        self.byaction=[]
        for i,j in zip(amounts.cumsum()-amounts,amounts.cumsum()):
            c=self.cases[i:j]
            gram=g[np.ix_(c,c)]
            self.byaction.append((slice(i,j),cholesky(gram,lower=True,check_finite=False)))
    def forward(self,u):
        out=np.zeros_like(u)
        for ix,L in self.byaction:out[ix]=L@u[ix]
        return out
    def backward(self,v):
        out=np.zeros_like(v)
        for ix,L in self.byaction:out[ix]=L.T@v[ix]
        return out
    def align(self,flow):
        return np.bincount(self.pos,flow,minlength=self.sz)-np.bincount(self.neg,flow,minlength=self.sz)
    def contrasts(self,field):
        a=field[self.cases,self.ids]
        return a[self.pos]-a[self.neg]
    def vector(self,diff):
        out=np.zeros((self.n,self.d))
        out[self.cases,self.ids]=diff
        return out
    def fit(self,scores,**kw):
        return self.solve(self.p.gaps(scores,kw.pop('margin',.5)),**kw)
    def solve(self,gaps,H=1.,M=4.,tau=.3,kind='lse',maxiter=1000,tol=1e-10):
        assert min(H,M)>=0 and tau>0 and np.isfinite([H,M,tau]).all()
        sh,sm=H**.5,M**.5
        offset=self.num if H else 0
        dim=offset+(self.sz if M else 0)
        criterion={'lse':lse,'sq':quadratic}[kind]
        def evaluate(x,full=False):
            v=np.zeros(self.sz)
            if H:v+=sh*x[:offset][self.reindex]
            if M:v+=sm*self.forward(x[offset:])
            z=gaps-v[self.pos]+v[self.neg]
            loss,f=criterion(z,self.p.cases,self.n,tau)
            a=self.align(f)
            grad=x.copy()
            if H:grad[:offset]-=sh*np.bincount(self.reindex,a,minlength=offset)
            if M:grad[offset:]-=sm*self.backward(a)
            if full:return v,loss,f,z,grad,a
            return loss+.5*norm2(x),grad
        x=np.zeros(dim)
        if dim:
            fit=minimize(evaluate,x,method='L-BFGS-B',jac=True,options={'ftol':tol,'gtol':tol**.6,'maxiter':maxiter,'maxls':60,'maxcor':12})
            assert fit.success,(fit.message,fit.nit,dim)
            x=fit.x
        field,loss,f,z,grad,a=evaluate(x,True)
        # Derive actual corrections from the common flow, not from independent fitted vectors.
        d=self.vector(a)
        assert np.allclose(d.sum(1),0,atol=1e-8)
        b=H*d.sum(0)
        coeff=self.K@d
        u=b+M*coeff
        implied=self.contrasts(u)
        shared=H*norm2(d.sum(0))
        mem=M*np.sum(d*coeff)
        dual=float(f@(gaps-z)+loss-.5*(shared+mem))
        primal=loss+.5*norm2(x)
        gap=primal-dual
        cert=norm2(grad)*.5
        # Dual differs from the primal objective by the squared stationarity residual.
        assert abs(gap-cert)<1.e-6*max(1,primal)
        assert abs(gap)<1e-5*max(1.,primal),(gap,primal,dim)
        error=float(np.max(np.abs(implied-(gaps-z))))
        replay=criterion(gaps-implied,self.p.cases,self.n,tau)[0]+.5*(shared+mem)
        assert abs(replay-dual)<2.e-4*max(1.,primal),(replay,dual)
        sums=np.bincount(self.p.cases,f,minlength=self.n)
        assert np.all(sums<=1+1.e-8)and np.min(f)>=-1.e-9
        assert min(mem,shared)>=-1.e-6
        stats=dict(H=H,M=M,temp=tau,func=kind,n=self.n,narc=len(gaps),mass=float(f.sum()),
              support=int(sum(sums>1e-6)),nnz=int(np.count_nonzero(abs(d)>1e-6)),
              prim=primal/self.n,dual=dual/self.n,gap=gap/self.n,replay=replay/self.n,err=error,
              hilbert=mem/self.n,shared=shared/self.n,steps=int(fit.nit)if dim else 0)
        return Result(H,M,b,d,f,stats)
def test():
    from scipy.optimize import check_grad
    rng=np.random.default_rng(281);runs=0
    for trial in range(6):
        n=7+trial;dim=9
        a=rng.normal(size=(n,4));K=a@a.T/4
        cases=np.repeat(np.arange(n),rng.integers(0,7,n))
        pos=rng.integers(0,dim,len(cases))
        neg=(pos+1+rng.integers(0,dim-1,len(cases)))%dim
        p=Problems('node',dim,list(range(n)),[None]*len(pos),cases,pos,neg)
        g=rng.normal(size=len(pos))
        c=Factor(p,K)
        for fun,mode in [(lse,'lse'),(quadratic,'sq')]:
            assert check_grad(lambda x:fun(x,cases,n,.3)[0],lambda x:fun(x,cases,n,.3)[1],g)<1.e-5
            for H,M in [(0,0),(1,0),(0,2),(.5,1),(8,4)]:
                kw=dict(H=H,M=M,kind=mode,tol=1e-13)
                sol=c.solve(g,**kw)
                f=sol.flow
                out=np.zeros((n,dim))
                np.add.at(out,(cases,pos),f)
                np.add.at(out,(cases,neg),-f)
                assert np.allclose(sol.residual,out)
                assert np.allclose(sol.read(c.K),H*out.sum(0)+M*(c.K@out))
                v=rng.normal(size=g.shape);eps=5.e-4
                pm=[c.solve(g+eps*sgn*v,**kw).stats['prim']for sgn in [-1,1]]
                assert abs(n*(pm[1]-pm[0])/(2*eps)-f@v)<.001
                runs+=1
    print('verified',runs,'instance combinations, independent signed maps and derivatives',flush=True)
if __name__=='__main__': test()


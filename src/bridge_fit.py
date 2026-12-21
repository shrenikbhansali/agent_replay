"""320. Response of an additive external learner to model drift, with or without independent probes."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from dataclasses import dataclass
from scipy.sparse import csr_matrix
from scipy.special import expit
from collections import Counter
def similarity(phrases,extra):
    """Fixed word and bigram indicator map. Its norm includes unseen features. No IDF or fitted vocabulary."""
    seen={}
    def index(queries):
        idx=[];vals=[];offset=[0]
        for row in queries:
            toks=row.split()
            keys=sorted(set(toks)|{x+'|'+y for x,y in zip(toks,toks[1:])})
            for k in keys:idx.append(seen.setdefault(k,len(seen)))
            vals.extend([1./max(1,len(keys))**.5]*len(keys))
            offset.append(len(vals))
        return vals,idx,offset
    t=index(phrases);v=index(extra)
    f=csr_matrix(t,shape=(len(phrases),len(seen)))
    g=csr_matrix(v,shape=(len(extra),len(seen)))
    return (f@f.T).toarray(),(g@f.T).toarray()
@dataclass
class Fit:
    coef:np.ndarray
    charges:np.ndarray
    error:float
    def parts(self,X,K):
        assert X.ndim==3 and K.shape==(len(X),len(self.charges))
        return X@self.coef,K@self.charges
    def evaluate(self,X,K):
        u,v=self.parts(X,K)
        return u+v
def gain(L,U):
    """n/q per creation date. The overall scale matches a sum-form training loss."""
    idx=Counter(L);cal=Counter(U)
    assert set(idx)==set(cal)
    return np.array([idx[k]/cal[k]for k in U],float)
class Issuer:
    """Reusable exact normal equations. Covariates X are n x alternatives x rule features.
    K is an unscaled n x n query kernel, with one independent memory coordinate per option slot.
    If m is a positive memory multiplier, memory is penalized by ||v||²/(2m).
    """
    def __init__(self,X,K,L,U,R=8.,M=.1,alpha=1.):
        L=np.asarray(L,dtype=int);U=np.asarray(U,dtype=int)
        assert len(set(L)|set(U))==len(L)+len(U)
        assert X.ndim==3 and K.shape==(len(X),len(X))
        assert R>0 and M>=0 and alpha>=0 and len(L)>0
        self.X=X;self.K=K;self.L=L;self.U=U
        self.R=R;self.M=M;self.a=alpha
        self.width=X.shape[1];d=X.shape[2]
        self.A=X[L].reshape(-1,d);self.B=X[U].reshape(len(U)*self.width,d)
        if M:
            self.gram=cho_factor(np.eye(len(L))+M*K[np.ix_(L,L)],lower=True,check_finite=False)
            self.mat2=M*K[np.ix_(L,U)]
        self.proj=self.D(self.A)
        gram=self.A.T@(self.proj+alpha*self.A)+R*np.eye(d)
        assert np.allclose(gram,gram.T,atol=1.e-8)
        self.code=cho_factor(gram,lower=True)
    def D(self,Z):
        if self.M==0:return Z
        shape=Z.shape
        return cho_solve(self.gram,Z.reshape(len(self.L),-1),check_finite=False).reshape(shape)
    def fit(self,b,g=None):
        """Positive b is a target for training rows. For bridge correction use g=−(n/q)(m_now−m_past) on probes."""
        b=np.asarray(b,float);A=self.A;B=self.B;a=self.a
        assert b.shape==(len(self.L),self.width)
        if g is None:g=np.zeros((len(self.U),self.width))
        assert g.shape==(len(self.U),self.width)
        h=b-(self.mat2@g if self.M else 0.)
        rhs=A.T@(self.D(h)+a*b).reshape(-1)+(1.+a)*(B.T@g.reshape(-1))
        w=cho_solve(self.code,rhs)
        r=self.D(h-(A@w).reshape(b.shape))
        charges=np.zeros((len(self.K),self.width))
        charges[self.L]=self.M*r;charges[self.U]=self.M*g
        p=(A@w).reshape(b.shape)
        # Check the simultaneous stationarity conditions rather than just the reduced system.
        e=r-b+p+self.K[self.L]@charges
        q=A.T@(r+a*(b-p)).reshape(-1)+(1.+a)*B.T@g.reshape(-1)-self.R*w
        err=max(float(abs(e).max()),float(abs(q).max()))
        assert err<1.e-7,(err,self.R,self.M)
        return Fit(w,charges,err)
def tests():
    import json
    from pathlib import Path
    rng=np.random.default_rng(320)
    high=0.;n=0
    for alphabet in [4,7]:
        for alpha in [0.,.2,1.,4.]:
            for M in [0.,.1,1.,8.]:
                for i in range(10):
                    K=alphabet;z=11;Z=7;p=8;l=10;u=5
                    x=rng.normal(size=(l+u,K,z))
                    x[:,:,2]=x[:,:,0]-x[:,:,1] # singular feature dictionary
                    phi=rng.normal(size=(l+u,Z))
                    phi[1]=phi[2]
                    gram=phi@phi.T
                    basis=np.kron(phi,np.eye(K))
                    b=rng.normal(size=(l,K))
                    g=rng.normal(size=(u,K))
                    R=(.3,8.)[i%2]
                    learner=Issuer(x,gram,range(l),range(l,l+u),R,M,alpha)
                    f=learner.fit(b,g)
                    h,w=f.parts(x,gram)
                    dense=np.hstack([x.reshape(-1,z),basis*np.sqrt(M)])
                    no=dense.copy();no[:,z:]=0
                    A=np.vstack([dense[:l*K],np.sqrt(alpha)*no[:l*K]])
                    B=np.vstack([dense[l*K:],np.sqrt(alpha)*no[l*K:]])
                    y=np.r_[b.ravel(),np.sqrt(alpha)*b.ravel()]
                    delta=np.r_[g.ravel(),np.sqrt(alpha)*g.ravel()]
                    reg=np.r_[np.full(z,R),np.ones(basis.shape[1])]
                    sol=np.linalg.solve(A.T@A+np.diag(reg),A.T@y+B.T@delta)
                    err=max(np.max(abs(f.coef-sol[:z])),np.max(abs((h+w).ravel()-dense@sol)),f.error)
                    high=max(high,err);n+=1
                    assert err<1.e-7
    # Rank obstruction at a fixed context. Stop always takes the first item, full can choose any.
    ranks=[]
    for k in range(2,22):
        q=np.eye(k);mix=q-q[0]
        assert np.linalg.matrix_rank(mix)==k-1 and np.all(np.any(mix!=0,axis=0))
        ranks.append(k-1)
    # In a finite population, calculate every assignment of Bernoulli feedback for a simple additive learner.
    import itertools
    w=rng.normal(size=6);m=rng.normal(size=6);f=rng.normal(size=6);z=rng.normal(size=6)
    errs=[]
    for y in itertools.product([0.,1.],repeat=6):
        y=np.asarray(y)
        def loss(t):return np.logaddexp(0.,t)-y*t
        d=loss(w+f)-loss(w+z)-loss(m+f)+loss(m+z)
        def cf(t):return np.logaddexp(0.,t)
        gap=d-(cf(w+f)-cf(w+z)-cf(m+f)+cf(m+z))
        errs.append(float(abs(gap).max()))
    assert max(errs)<1.e-13
    out=Path(__file__).resolve().parents[1]/'results/skills/bridge320.json'
    v=dict(normal_equations=n,max_error=high,ranks=ranks,logistic_label_assignments=len(errs),max_interaction_error=max(errs))
    out.write_text(json.dumps(v,indent=2)+'\n')
    print('passed',v)
if __name__=='__main__':tests()

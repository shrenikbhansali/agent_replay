"""330. A single joint quadratic update. No outcomes, logs or benchmark dependencies."""
import numpy as np,torch
def tensor(x,device):
    if isinstance(x,torch.Tensor):return x.to(dtype=torch.float64,device=device)
    return torch.as_tensor(np.array(x,copy=True),device=device,dtype=torch.float64)
def eye(n,a):return torch.eye(n,dtype=a.dtype,device=a.device)
def mat(t):return t.flatten(0,1)
def center(t):return t-t.mean(1,keepdim=True)
def maxabs(t):return t.abs().max().item()
def helmert(d,a):
    t=eye(d,a)
    for i in range(1,d):t[i,:i]=-1./i
    return (t[1:]/t[1:].norm(dim=1,keepdim=True))
def factor(p):
    # The uniform version of this local precision is the mean removal projection.
    k=p.shape[1];D=helmert(k,p)
    assert (p>0.).all()and maxabs(p.sum(1)-1.)<1.e-9
    v=D@p[:,:,None]
    L=k*((p[:,None,:]*D)@D.T-v@v.mT)
    S=torch.linalg.cholesky(L).mT@D
    assert maxabs(S.mT@S-k*(torch.diag_embed(p)-p[:,:,None]*p[:,None,:]))<1.e-9
    return S
def encode(S,F):return mat(S@F)
def conj(S,X):return mat(S@X)
def assign(S,X):return S.mT@X.view(S.shape[0],S.shape[1],-1)
def blocks(G,n,r):
    return G.view(n,r,n,r).diagonal(dim1=0,dim2=2).permute(2,0,1)
def memory(S,K):
    n,r,k=S.shape
    assert K.shape==(n,n)
    G=mat(S)@mat(S).T
    G.view(n,r,n,r).mul_(K[:,None,:,None])
    return G
def read(K,d):return (K@d.flatten(1)).view(len(K),*d.shape[1:])
def norm(F,n=None):
    return float((center(F[:n])**2).sum(-1).mean())
def scales(bank,n=None):return {key:norm(F,n)for key,F in bank.items()}
def gram(S,bank,K,lr):
    G=None
    for k,F in bank.items():
        if lr.get(k,0.)<=0.:continue
        T=encode(S,F[:len(S)])
        if G is None:G=(T@T.T).mul_(lr[k])
        else:G.addmm_(T,T.T,alpha=lr[k])
    if lr.get('m',0.)>0.:
        B=memory(S,K[:len(S)])
        G=B.mul_(lr['m'])if G is None else G.add_(B,alpha=lr['m'])
    assert G is not None
    return G
def solve(G,S):
    n,r,k=S.shape
    G.diagonal().add_(1.)
    C=torch.linalg.cholesky(G)
    Q=torch.cholesky_solve(eye(n*r,S),C)
    a=eye(r,S)-blocks(Q,n,r)
    s2=(S*(a@S)).sum(1)
    assert maxabs(Q-Q.T)<1.e-8 and s2.min()>-1.e-8 and torch.isfinite(s2).all()
    return Q,s2.clamp(min=0.).sqrt()
class Fit:
    """An update of three coupled parameter groups. Last dimension of a response indexes replications."""
    def __init__(self,S,bank,K,lr):
        self.S,self.F,self.K,self.lr=S,bank,K,lr
        self.n,self.r,self.k=S.shape
        self.Q,self.s=solve(gram(S,bank,K,lr),S)
    def loss(self,e):
        q=conj(self.S,e)
        return .5*(q*(q-self.Q@q)).sum(0)
    def fit(self,labels,base):
        z=conj(self.S,labels-base[:self.n,:,None])
        return assign(self.S,self.Q@z)
    def emit(self,d,tgt=slice(None)):
        for k,F in self.F.items():
            a=self.lr.get(k,0.)
            if a>0:
                w=(mat(F[:self.n]).T@mat(d))*a
                yield k,w,F[tgt]@w
        if self.lr.get('m',0.)>0.:
            v=d*self.lr['m']
            yield 'm',v,read(self.K[tgt],v)
    def additional(self,d,slice_):return sum(b for k,w,b in self.emit(d,slice_))
def test(n,k,seed):
    gen=np.random.default_rng(seed)
    def T(x):return tensor(x,'cpu')
    def rand(*shape):return T(gen.normal(size=shape))
    G=rand(n+3,n);K=G@G[:n].T
    bank=dict(w=rand(n+3,k,7),r=rand(n+3,k,12))
    lr=dict(w=.25,r=.7,m=.16)
    p=torch.softmax(rand(n,k),-1)
    S=factor(p)
    f=Fit(S,bank,K,lr)
    base=rand(n+3,k)
    y=rand(n,k,9)
    d=f.fit(y,base)
    X=torch.cat([*(mat(F)*lr[j]**.5 for j,F in bank.items()),torch.kron(G,eye(k,S))*lr['m']**.5],dim=1)
    A=X[:n*k]
    L=torch.block_diag(*(S.mT@S))
    H=A.T@L@A+eye(X.shape[1],S)
    w=torch.linalg.solve(H,A.T@L)
    oracle=w@mat(y-base[:n,:,None])
    R=X@oracle
    E=mat(rand(n,k,13))
    t=w@E
    risk=.5*(t*(H@t)).sum(0)
    out=[maxabs(R-mat(f.additional(d,slice(None)))),
         maxabs((w*(H@w)).sum(0).sqrt()-f.s.flatten()),maxabs(risk-f.loss(E.reshape(n,k,-1))),
         maxabs((R[:n*k]-mat(y-base[:n,:,None])).T@L@A+oracle.T)]
    assert max(out)<1.e-8,(n,k,seed,out)
    return max(out)
if __name__=='__main__':
    torch.set_num_threads(1)
    print('primal,stationarity,dual,norms,loss',max(test(n,k,seed)for n in (1,3,10)for k in (2,4,9)for seed in range(4)),flush=True)


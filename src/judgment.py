"""381. Simulate a learning record on one approved or rejected submission.
The functions in this module take a public world matrix, never a hidden world index."""
from types import SimpleNamespace as NS
import numpy as np
def channels(Y,K):
    """Input worlds begin with zero and the singleton worlds. Return required per-class mass and a certificate."""
    Y=np.asarray(Y,int);K=np.asarray(K,float)
    n,m=Y.shape;size=K.shape[1]
    assert K.shape==(n,size)and K.min()>-1.e-12 and np.max(abs(K.sum(1)-1))<1.e-10
    assert (Y[0]==0).all()and np.array_equal(Y[1:1+m],np.eye(m))and np.isin(Y,[0,1]).all()
    D=K[1:m+1]-K[0]
    A=np.maximum(0,D);R=np.maximum(0,-D)
    TV=R.sum(1)
    extra=K[0]-R.sum(0)
    return NS(positive=A,negative=R,minimum=TV,left=extra,total=1-TV.sum(),residual=K-K[0]-Y@D,
        n=m,w=Y,k=K)
def compile_one(Y,K,p=None,favorite=0):
    a=channels(Y,K);m=a.n
    if np.max(abs(a.residual))>1.e-10 or a.left.min()<-1.e-10:return None
    if not m:
        assert len(Y)==1
        return NS(law=np.asarray(K)[0],p=np.array([]),tv=a.minimum)
    if p is None:
        p=a.minimum.copy()
        p[favorite]+=a.total
    p=np.asarray(p,float)
    assert p.shape==(m,) and p.min()>=-1.e-10 and abs(1-p.sum())<1.e-10
    if (p-a.minimum).min()<-1.e-10:return None
    p=np.maximum(p,0);p/=p.sum()
    C=np.zeros_like(a.negative)
    if a.total>1.e-12:
        C=np.outer(np.maximum(0,p-a.minimum),np.maximum(0,a.left)/a.total)
    joint=np.stack([a.negative+C,a.positive+C],axis=1)
    assert np.max(abs(joint.sum(axis=2)-p[:,None]))<1.e-9
    law=np.divide(joint,p[:,None,None],out=np.zeros_like(joint),where=p[:,None,None]>0)
    fitted=np.einsum('ij,jk->ik',1-a.w,p[:,None]*law[:,0])+np.einsum('ij,jk->ik',a.w,p[:,None]*law[:,1])
    assert np.max(abs(fitted-a.k))<1.e-9
    return NS(p=p,tv=a.minimum,law=law)
def sample(a,send,rng):
    if not len(a.p):return rng.choice(len(a.law),p=a.law)
    j=int(rng.choice(len(a.p),p=a.p))
    bit=int(send(j));assert bit in (0,1)
    q=a.law[j,bit];return int(rng.choice(len(q),p=q/q.sum()))
def joint_oracle(m,s,alpha,beta,gamma=None,independent=False):
    """Exclusive worlds. H=0 none, 1 rejection, 2 approval. A=0 empty otherwise class+1."""
    assert 0<=s<m and 0<=alpha<=1 and 0<=beta<=1
    if gamma is None:gamma=min(alpha,beta)
    assert max(0,alpha+beta-1)-1.e-10<=gamma<=min(alpha,beta)+1.e-10
    K=np.zeros((m+1,m+1,3))
    K[0,0,:2]=[1-beta,beta]
    for j in range(m):
        both=alpha*beta if independent else (gamma if j==s else 0.)
        grade=1+int(j==s)
        K[j+1,j+1,grade]=both;K[j+1,j+1,0]=alpha-both
        K[j+1,0,grade]=beta-both;K[j+1,0,0]=1-alpha-beta+both
    return K.reshape(m+1,-1)
def ideal_write(Y,tau):
    """A full-information oracle writes a uniform correct class with probability tau whenever there is one."""
    assert 0<=tau<=1
    w=Y.sum(1)
    return np.column_stack([1.-tau*(w>0),tau*Y/np.maximum(1,w)[:,None]])
def balanced(Y,tau,p=None):
    """TV-optimal one-sided write rule for the oracle above. Includes orders of the same multiset."""
    assert 0<=tau<=1
    m=Y.shape[1]
    if not m:return 0.,0.,np.empty(0),np.ones((len(Y),1))
    d=Y.sum(1).max()
    z=1/m if p is None else np.min(p)
    delta=max(0.,tau-z,tau*(d-1)/(d+1))
    r=tau-delta
    if p is None:
        p=np.full(m,r);p[0]+=1-m*r
    K=np.column_stack([1-r*Y.sum(1),r*Y])
    assert np.max(np.sum(abs(K-ideal_write(Y,tau)),axis=1))<=2*delta+1.e-10
    assert compile_one(Y,K,p)is not None
    return delta,r,p,K
def two_records(m,incumbent,alpha,beta,send,draw):
    """Constant-time sampler around an incumbent with maximal service.
    draw is two independent uniforms. Archive and harness marginal rates are prescribed.
    Input classes must be mutually exclusive. On the incumbent response both records overlap maximally.
    """
    assert 0<=alpha<=1 and 0<=beta<=1 and 0<=incumbent<m
    p=1-(m-1)*alpha
    assert p>=max(alpha,beta)-1.e-12
    x,u=draw
    assert 0<=x<1 and 0<=u<1
    if x<p:
        j=incumbent;mass=p
    else:
        k=min(m-2,int((x-p)/alpha))
        j=k+(k>=incumbent);mass=alpha
    y=int(send(j));assert y in (0,1)
    rec=(j if y and u*mass<alpha else None)
    review=(y if j==incumbent and u*mass<beta else None)
    return rec,review

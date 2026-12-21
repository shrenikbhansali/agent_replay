"""Cross-check single-comparison characterization on finite public histories."""
import numpy as np,itertools,math
from functools import lru_cache
@lru_cache(maxsize=None)
def templates(sizes):
    J=np.array(list(itertools.product(*(range(k)for k in sizes))))
    S=np.array(list(itertools.product(*(range(-1,k)for k in sizes))))
    same=S[:,None,:]==J[None,:,:]
    channel=~same.any(-1)
    start=np.r_[0,np.cumsum(sizes)[:-1]]
    R=np.zeros((len(sizes),sum(sizes)))
    equal=np.zeros((len(S),sum(sizes)))
    E=np.zeros((len(J),len(sizes),sum(sizes)))
    for i,k in enumerate(sizes):
        R[i,start[i]:start[i]+k]=1.
        equal[S[:,i]>=0,start[i]+S[S[:,i]>=0,i]]=1.
        E[np.arange(len(J)),i,start[i]+J[:,i]]=1.
    return J,S,channel.astype(float),start,R,equal,E
def theorem(sizes,p):
    J,S,A,start,R,T,E=templates(sizes)
    # E[n,t] selects the coefficient on row t's submitted action.
    L=np.zeros((len(p),sum(sizes)))
    H=[]
    for t,k in enumerate(sizes):
        v=J[:,np.arange(len(sizes))!=t]
        groups=(v[:,None,:]==v[None,:,:]).all(-1).astype(float)
        H.append((groups*p[None,:])@E[:,t])
        L-=(groups@p-p)[:,None]*E[:,t]
    M=np.concatenate([R,*H,L[p==0]])
    # All constraints that a contrast sum to zero, have mean zero on each full conditional,
    # and that the weighted score vanish at impossible joint assignments.
    return M,L,H
def basis(M,tol=1e-8):
    v,r=np.linalg.eigh(M.T@M)
    return r[:,v<tol]
def check(sizes,p):
    J,S,A,start,R,T,E=templates(sizes)
    x=p>0
    w=(A@p)[:,None]
    # World-expectation system for probability-weighted candidate scores.
    B=A[:,x]
    W=T*w
    sol=np.linalg.lstsq(B,W,rcond=None)[0]
    actual=np.vstack([R,W-B@sol])
    M,L,H=theorem(sizes,p)
    G=basis(actual)
    G0=basis(M)
    assert G.shape==G0.shape
    assert np.max(abs(G@G.T-G0@G0.T))<1.e-6
    if G.shape[1]:
        assert np.max(abs((sol-L[x])@G))<1.e-6
        assert np.max(abs(A@L@G-W@G))<1.e-6
    # Compare with the slice constraints alone. This is insufficient at structural zeros.
    G1=basis(np.concatenate([R,*H]))
    return G.shape[1],G1.shape[1]
def run():
    rng=np.random.default_rng(427);counts={}
    for sizes in ((2,), (3,), (4,), (2,2),(2,3),(3,3),(2,2,2),(2,3,3),(3,3,3)):
        n=math.prod(sizes)
        if n<=8:lst=[np.array(p,dtype=float)for p in itertools.product(range(2),repeat=n)if any(p)]
        else:lst=[np.ones(n)]
        lst+=list(rng.integers(0,3,(350,n)).astype(float))
        c=[0,0,0]
        for p in lst:
            if p.sum()==0:continue
            d,d0=check(sizes,p)
            c[0]+=1;c[1]+=d>0;c[2]+=d0>d
        counts[sizes]=c
    print('checked, nontrivial subspaces, support condition active',counts)
    print('totals',np.sum(list(counts.values()),axis=0).tolist())
    # Dependent and strictly positive law. The third choice can reveal a shared state,
    # but no information about the orientation of 0 vs 1 within those two options.
    sizes=(3,3)
    P=np.array([[1,1,3],[1,1,3],[2,2,9]],float)
    assert check(sizes,P.ravel())==(2,2)
    J,S,B,start,U,T,E=templates(sizes)
    c=np.array([1.,-1.,0.,-1.,1.,0.]);M,L,_=theorem(sizes,P.ravel())
    assert np.allclose(M@c,0.)
    print('dependent example',np.round((L@c/P.ravel()).reshape(3,3),6).tolist())
    # A nonzero correction that cancels across rows on missing support.
    P=np.array([[1,1,0,2],[1,1,2,0],[0,2,1,1],[2,0,1,1]],float)
    sizes=(4,4)
    J,S,A,start,R,T,E=templates(sizes);p=P.ravel()
    M,L,H=theorem(sizes,p)
    x=np.array([.5,.5,-.5,-.5])
    c=np.r_[x,x];one=np.r_[x,0*x]
    assert np.max(abs(M@c))<1.e-8
    assert np.max(abs(M@one))>1.
    assert np.max(abs(np.concatenate([R,*H])@one))<1.e-8
    assert np.allclose(A@L@c,(A@p)*(T@c))
    print('cancellation',check(sizes,p),np.round((L@c).reshape(4,4),4).tolist(),flush=True)
    print('OK')
if __name__=='__main__':run()

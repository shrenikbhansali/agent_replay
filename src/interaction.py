"""324. Mixed policy effects from shared terminal outcomes. Integer identities and probability checks."""
import numpy as np
from itertools import product,combinations
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys,os,itertools,time,json
ROOT=Path(__file__).resolve().parents[1]
BITS=np.array(list(product(range(2),repeat=3)),int)
# One row per pair and background. Last row is the three-way interaction.
MIX=np.array([np.prod(2*BITS[:,[i,j]]-1,1)*(BITS[:,k]==l)
              for i,j,k in [(0,1,2),(0,2,1),(1,2,0)]for l in (0,1)]
             +[np.prod(2*BITS-1,1)],int)
BOTH=np.array([[1,0,0,-1,-1,0,0,1]],int)
QUAD=np.array([0,3,4,7])
SIGNS=np.array([1,-1,-1,1])
def partitions(n):
    def visit(e,m):
        if len(e)==n:
            yield e
        else:
            for a in range(m+2):yield from visit(e+(a,),max(m,a))
    yield from visit((0,),0)
def centered(x):return np.any(x!=0,axis=-1)
def rectangles(f,pi=None,tau=None,check=False):
    """G(x,x',y,y') is a mixed difference of one-hot terminal decisions.
    p and q correspond to independent replacement of each side, keeping the other fixed.
    """
    a,b=f.shape;n=f.max()+1
    pi=np.full(a,1/a)if pi is None else pi
    tau=np.full(b,1/b)if tau is None else tau
    W=pi[:,None,None,None]*pi[None,:,None,None]*tau[None,None,:,None]*tau[None,None,None,:]
    diff=f[:,None,:]!=f[None,:,:]
    d=diff@tau
    q0=np.sum((f[:,:,None]!=f[:,None,:])*tau[None,:,None]*tau[None,None,:],(1,2))
    p=float(pi@d@pi)
    q=float(pi@q0)
    V=np.eye(n,dtype=np.int16)[f]
    g=V[:,None,:,:]-V[None,:,:,:]
    A=g[:,:,:,None,:]-g[:,:,None,:,:]
    s=np.count_nonzero(A,axis=4)
    need=s>0
    r=float(np.sum(W*need));use=float(np.sum(W*s))
    assert np.allclose(W.sum(),1.)
    assert r+1.e-12>=p*q and r<=2*min(p,q)+1.e-12 and use+1.e-12>=2*r
    if check:
        # Independent characterization without vector subtraction.
        qd=f[:,:,None]!=f[:,None,:]
        assert np.array_equal(need,(diff[:,:,:,None]|diff[:,:,None,:])&(qd[:,None,:,:]|qd[None,:,:,:]))
        t=(need@tau)@tau
        h=d*np.maximum(q0[:,None],q0[None,:])
        assert np.min(t-h-d*(1-d)**2)>-1.e-11 and pi@h@pi+1.e-11>=p*q
        if np.min(tau)>.01 and np.min(pi)>.01:
            latin=bool(np.all(diff.all(2)|~diff.any(2))and np.all(qd.all(0)|~qd.any(0)))
            assert latin==bool(abs(r-p*q)<1.e-12)
    return dict(model=p,external=q,product=p*q,rectangle=r,expected=use)
def rank(x):
    return 0 if min(x.shape)==0 else int(np.linalg.matrix_rank(x))
def certificate(t,check=False):
    x=np.asarray(t,int)
    k=int(x.max()+1)
    F=np.eye(k,dtype=int)[x]
    C=MIX@F
    U=centered(C.T)
    L=BOTH@F
    V=centered(L.T)
    m=rank(C)
    n=int(U.sum());v=int(V.sum())
    # Affine one-hot columns on a cube must be constant or a literal.
    extent=F.sum(0)
    linear=0
    for j in range(k):
        b=F[:,j]
        fixed=bool((b==1).all()or np.any((b[:,None]==BITS).all(0))or np.any((b[:,None]==1-BITS).all(0)))
        assert fixed==(not U[j])
        linear+=int(fixed)
    assert n==k-linear and (n==0 or k-1<=n<=k)
    assert (not n)==(k==1 or(k==2 and linear>0))
    D=np.array([BITS[i]-BITS[j]for i,j in combinations(range(8),2)if t[i]==t[j]],int).reshape(-1,3)
    assert m==k-4+rank(D)
    stats=rectangles(x.reshape(2,4),check=check)
    assert (stats['rectangle']>0)==(stats['model']*stats['external']>0)
    if check:
        assert np.all(extent>0)and np.array_equal(x,np.argmax(F,axis=1))
        assert v in (0,2,3,4)
        assert m<=n and np.all(~V|U)
        # An independent basis by subtracting the additive interpolant through the origin and its neighbors.
        R=F-F[0]-BITS@(F[[4,2,1]]-F[0])
        assert np.array_equal(U,centered(R.T))and rank(R)==m and rank(np.vstack([R,C]))==m
        assert (SIGNS@F[QUAD]==L).all()
        # Worst-case one-hot feedback with an extra outside answer, grouped by identical coefficient.
        A=np.column_stack((C,np.zeros(len(C),int)))
        counts=Counter(tuple(h)for h in A.T)
        single=k+1-max(counts.values())
        assert 0<=single<=n
    return dict(actions=k,unique4=len(set(x[QUAD])),raw=n,rank=m,paid=int(n>0),quad=v,quadpaid=int(v>0),
        nonadd=int(n>0),third=int(centered(C[-1])),**stats),C,U,L,V
@lru_cache(8192)
def table(t):return certificate(t)
def canonical(a):
    d={}
    return tuple(d.setdefault(v,len(d))for v in a)
def test():
    tic=time.monotonic();rng=np.random.default_rng(324)
    hist=Counter();qhist=Counter();reps=0;n=0
    for t in partitions(8):
        z,c,u,l,v=certificate(t,True)
        n+=1
        hist[int(z['actions']),int(z['rank']),int(z['raw'])]+=1
        qhist[z['quad']]+=1
        for i in range(2):
            X=np.array(t).reshape(2,4)
            a=rng.dirichlet(np.ones(2));b=rng.dirichlet(np.ones(4))
            rectangles(X,a,b,True);reps+=1
    assert n==4140
    base=n
    for t in partitions(9):
        rectangles(np.array(t).reshape(3,3),check=True)
        n+=1
    assert n-base==21147
    for _ in range(3000):
        a,b=rng.integers(2,10,size=2);K=rng.integers(2,8)
        f=rng.integers(K,size=(a,b))
        rectangles(f,rng.dirichlet(np.ones(a)),rng.dirichlet(np.ones(b)),True)
        reps+=1
    from shop_world import sha
    res=dict(job=os.environ['SLURM_JOB_ID'],program=sha(Path(__file__)),cube=base,other=n-base,weighted=reps,
         hist={','.join(map(str,k)):hist[k]for k in sorted(hist)},quad=dict(qhist),elapsed=time.monotonic()-tic)
    out=ROOT/'results'/'skills'/'check324.json'
    assert not out.exists()
    out.write_text(json.dumps(res,indent=1))
    print('verified',base,n-base,reps,dict(qhist),round(res['elapsed'],3),flush=True)
if __name__=='__main__':test()


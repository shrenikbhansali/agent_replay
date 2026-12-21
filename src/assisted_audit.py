"""Four rounds for exactly 50,000 fixed rows with free covariates.

NumPy only. Include a column of ones in F, one to seven independent
columns total. Prices are one for current, total two for profiles.
Example, with functions returning 0 or 1 for each supplied row ID:

    sample = audit(F, current_error, [old1_error, old2_error],
                   np.random.default_rng(82))
    print(sample.regressions, sample.cost, sample.rounds)
    # Other fixed queries may be evaluated on sample.rows in this order.
    print(sample.total(sample.hit))
    print(sample.total(F[sample.rows]))   # close to F.sum(0)

Use requests() for an asynchronous backend. Commit current and previous
requests in each wave together and send (current_errors, previous_errors)
of shape (len(current),), (k,len(previous)). The last batch includes all
charged profile requests. Keep exact input order. Design results concern
a fixed table, fixed feature space and each fixed query separately. In
floating point use a well-scaled basis and check sample.calibration_error.
No interval or post-selection guarantee for these fitted estimates.
"""
from dataclasses import dataclass
from math import isqrt
from fractions import Fraction
import numpy as np

N=50_000
SIZE=384
PILOTS=(256,1024,4096,15360)
BURST=PILOTS[-1]+2*SIZE
CUTOFF=9/16
EMPTY=np.zeros(0,dtype=np.int64)

@dataclass(frozen=True)
class Request:
    phase:str
    current:np.ndarray
    previous:np.ndarray

@dataclass(frozen=True)
class Sample:
    rows:np.ndarray
    hit:np.ndarray
    previous:np.ndarray
    weights:np.ndarray
    base_weights:np.ndarray
    draws:np.ndarray
    rank:int
    repeats:int
    eigen_min:float
    calibration_error:float
    cost:int
    rounds:int
    info:dict

    def total(self,values,*,adjust=True):
        """Each usable row goes on the leading axis."""
        vals=np.asarray(values,float)
        if not vals.ndim or vals.shape[0]!=len(self.rows)or not np.isfinite(vals).all():
            raise ValueError('Supply one finite response per usable row, leading axis')
        w=self.weights if adjust else self.base_weights
        return np.tensordot(w,vals,axes=(0,0))

    @property
    def regressions(self):
        return self.total((self.hit[None,:]&~self.previous).T)


def boolean(a,shape):
    a=np.asarray(a)
    if a.shape!=shape or not np.all((a==0)|(a==1)):
        raise ValueError('Expected binary reply of shape '+str(shape))
    return a.astype(bool)


def basis(F):
    x=np.asarray(F,float)
    if x.ndim!=2 or x.shape[0]!=N or not 1<=x.shape[1]<=7 or not np.isfinite(x).all():
        raise ValueError('Expected an n by d finite feature matrix for n=50000 and 1<=d<=7')
    if not (x[:,0]==1).all():raise ValueError('First column must be an intercept equal to one')
    z=x[:,1:]-x[:,1:].mean(0)
    scale=np.linalg.norm(z,axis=0)
    if not np.all(np.isfinite(scale)&(scale>0)):
        raise ValueError('Center, rescale and remove redundant columns first')
    Z=np.column_stack([np.full(N,1/np.sqrt(N)),z/scale])
    U,s,_=np.linalg.svd(Z,full_matrices=False)
    if s[-1]<1e-10*s[0]:
        raise ValueError('Provide a well-conditioned independent basis for the feature space')
    return U


def training(U,rng):
    """Condition an isotropic Gram on its lower eigenvalue. No grades read."""
    d=U.shape[1]
    proba=np.einsum('ij,ij->i',U,U)/d
    assert np.all(proba>0) and abs(proba.sum()-1)<1e-9
    proba/=proba.sum()
    repeats=0
    while True:
        draws=rng.choice(N,SIZE,replace=True,p=proba)
        ids,cnt=np.unique(draws,return_counts=True)
        u=U[ids]
        w=cnt/(SIZE*proba[ids])
        lhs=u.T*w
        gram=lhs@u
        low=np.linalg.eigvalsh(gram)[0]
        if low>=CUTOFF:break
        repeats+=1
    # The additional rows are audited exactly but are not used for fitting.
    covered=np.zeros(N,bool);covered[ids]=True
    other=np.flatnonzero(~covered)
    missing=SIZE-len(ids)
    if missing:
        fill=other[np.argsort(-proba[other],kind='stable')[:missing]]
        covered[fill]=True
        train=np.r_[ids,fill]
    else:train=ids
    return train,draws,np.linalg.solve(gram,lhs),np.flatnonzero(~covered),repeats,float(low)


def stopping(y):
    for p in PILOTS:
        h=int(y[:p].sum())
        if h>=64 or p==PILOTS[-1]:return p,h
    raise AssertionError


def left(b,p,H):
    v=H+7+isqrt(4*H)
    size=-(-2*b*v//(p+2*v))
    step=1<<max(0,(size-1).bit_length()-4)
    return min(b-BURST,3*(b-p)//4,-(-size//step)*step)


def slots(b,H,L,c):
    base=1+53*b*c//(52*(b-L)+106*c)
    if H>=9:base=max(base,c+2)
    return min((L-1)//2,base)


def expansion(b,p,H,L,c,C):
    J=slots(b,H,L,c)
    J0=slots(b,H,L,c-1) if c else J
    u=Fraction(b-p,b-p-2*J)
    v=Fraction(b-p,b-p-2*J0)
    z=Fraction(C-c,L-2*J)
    return H+(C-H)*u-(c-H)*(1-z)*(u-v)


def requests(F,rng,k=2):
    """Yield up to four requests, then return a Sample in StopIteration.value."""
    if k not in (1,2):raise ValueError('Use one or two predecessors of total price two')
    U=basis(F)
    train,draws,reg,avail,repeats,low=training(U,rng)
    tail=rng.permutation(avail)
    y=np.zeros(N,bool)
    paid=np.zeros(N,bool)
    cost=rounds=0
    def buy(label,cur,prev=EMPTY):
        nonlocal rounds,cost
        if not len(cur)and not len(prev):return np.zeros((k,0),bool)
        cost+=len(cur)+2*len(prev)
        if cost>N or paid[cur].any()or len(np.unique(cur))!=len(cur):
            raise RuntimeError('Illegal budget or duplicate purchase')
        assert len(np.unique(prev))==len(prev)and paid[prev].all()and y[prev].all()
        rounds+=1
        ans,old=yield Request(label,cur.copy(),prev.copy())
        y[cur]=boolean(ans,cur.shape);paid[cur]=True
        return boolean(old,(k,len(prev)))

    yield from buy('start',np.r_[train,tail[:BURST]])
    K=int(y[train].sum())
    unused=2*(SIZE-K);r=0
    while unused>=3:
        unused-=1+2*int(y[tail[r]])
        r+=1
    required=np.r_[train,tail[:r]]
    must=required[y[required]]
    D=len(must);R=N-len(required);b=R-2*D
    assert b==N-3*SIZE+unused and 0<=unused<=2 and 0<=r<=2*SIZE
    core=tail[r:r+b]
    p,H=stopping(y[core[:PILOTS[-1]]])
    L=left(b,p,H)
    assert 2<L and b-L>=BURST
    yield from buy('extend',core[BURST-r:b-L])
    c=int(y[core[:b-L]].sum())
    J=slots(b,H,L,c);h=2*J
    assert 2<=h<L
    yield from buy('screen',core[b-L:b-h])
    early=core[:b-h];seen=early[y[early]];C=len(seen)
    choose=seen if C<=J else rng.choice(seen,J,replace=False)
    j=len(choose)
    profiles=np.r_[must,choose]
    marks=yield from buy('complete',core[b-h:b-2*j],profiles)
    q=expansion(b,p,H,L,c,C)
    measured=core[:b-2*j];non=measured[~y[measured]]
    assert 0<=q<=b and (j or q==0)and (len(non)or q==b)
    assert cost==N and rounds<=4
    rows=np.r_[required,choose,non]
    assert paid[rows].all() and np.array_equal(rows[y[rows]],profiles)
    prev=np.zeros((k,len(rows)),bool)
    prev[:,y[rows]]=marks
    w=np.r_[np.ones(len(required)),np.full(j,float(q*R/(b*max(1,j)))),
            np.full(len(non),float((b-q)*R/(b*max(1,len(non)))))]
    # Exact residual on required rows. Summing the known predictions on
    # every other row gives the following linear correction on training
    # responses. Use the original multiplicities only in reg.
    gap=U.sum(axis=0)-w@U[rows] if len(rows)<N else np.zeros(U.shape[1])
    adjusted=w.copy()
    adjusted[:reg.shape[1]]+=gap@reg
    err=float(np.linalg.norm(U.sum(axis=0)-adjusted@U[rows]))
    if err>1.e-7 or not np.isfinite(err):
        raise ArithmeticError('Unexpected calibration error')
    info=dict(K=K,r=r,D=D,R=R,b=b,p=p,H=H,L=L,c=c,J=J,C=C,j=j,
              nonhits=len(non),q=[q.numerator,q.denominator],extra=h-2*j)
    return Sample(rows,y[rows],prev,adjusted,w,draws,U.shape[1],repeats,low,err,cost,rounds,info)


def audit(F,current,predecessors,rng):
    """Callback form, where every callable handles a whole vector of ids."""
    old=tuple(predecessors)
    gen=requests(F,rng,len(old))
    req=next(gen)
    while True:
        y=current(req.current.copy()) if len(req.current)else np.empty(0,bool)
        x=np.asarray([f(req.previous.copy())for f in old]) if len(req.previous)else np.empty((len(old),0),bool)
        try:req=gen.send((y,x))
        except StopIteration as done:return done.value

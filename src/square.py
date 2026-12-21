"""Opinion-free, one-batch review design for two binary endpoints.

The only data used to plan are symbols X0, X1, Y0, Y1. Every estimator
accepts just the requested, previously unobserved bits. See note 51.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np


OBJ=('regression','improvement','change','net')
SCORE=np.array([[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,1.,1.,0.],[0.,1.,-1.,0.]]).T
# Edges oriented from a main-diagonal state to the other state.
PAIR=np.array([[0,1],[3,2],[0,2],[3,1]])
A=.5*np.array([[1.,1.,0.,0.],[0.,0.,1.,1.],[1.,0.,1.,0.],[0.,1.,0.,1.]])
SGN=np.array([1.,1.,-1.,-1.])
C=np.eye(4)[PAIR[:,0]]-np.eye(4)[PAIR[:,1]]
G=SGN[:,None]*C
INV=np.linalg.pinv(G)
ROOT=Path(__file__).resolve().parents[1]
LIB=ROOT/'results/square'
NOMINAL=(2,5,10,25)


def edge_weights(f,d):
    return .5*(C@f+G@d)


def shift(f,u):
    return INV@(2*u-C@f)


def scores(f,d):
    """Values of g for each log by its two possible adjacent states."""
    return f[PAIR]+SGN[:,None,None]*d[...,PAIR,:]


def joint(x,y,theta):
    """X and Y are error rates. Free cell is P[X=Y=1]."""
    return np.stack([1-x-y+theta,y-theta,x-theta,theta],axis=-1)


def vertices(x,y):
    return joint(x,y,np.maximum(0.,x+y-1.)).clip(0.),joint(x,y,np.minimum(x,y)).clip(0.)


def marginal(x,y):
    return np.stack([1-x,x,1-y,y],axis=-1)


def worst(d,a,f,x,y):
    """Leading n-scaled quadratic formula maximized analytically on the coupling segment."""
    u=edge_weights(f,d)
    v0,v1=vertices(x,y)
    def eval_at(p):
        first=p@(d*d)-(p@d)**2
        b=p[PAIR]
        return first+(b.prod(1)*(1/a-2/b.sum(1)))@(u*u)
    l=eval_at(v0);h=eval_at(v1);m=eval_at((v0+v1)*.5)
    v=2*(h+l-2*m)
    b=h-l-v
    assert np.max(v)<1e-6
    frac=(-b/(2*np.minimum(v,-1e-20))).clip(0.,1.)
    return l+frac*(b+v*frac),frac


def shares(weights,b):
    """Integer largest remainders, fixed tie order. No true table is needed."""
    assert np.allclose(weights.sum(-1),1.) and weights.min()>=0
    goal=weights*b
    ideal=np.floor(goal).astype(int)
    extra=b-ideal.sum(-1,keepdims=True)
    rank=np.argsort(np.argsort(ideal-goal,axis=-1,kind='stable'),axis=-1,kind='stable')
    sizes=ideal+(rank<extra)
    assert np.all(sizes.sum(-1)==b)
    return sizes


def integer(f,d,weights,b):
    """Restrict the edge coefficients to the strata with nonzero attempt counts."""
    sizes=shares(weights,b)
    u=edge_weights(f,d)
    miss=np.where(sizes[...,None]==0,u,0.)
    new=u-miss+(sizes/b)[...,None]*miss.sum(-2,keepdims=True)
    ds=shift(f,new)
    assert np.max(abs(edge_weights(f,ds)-new))<1e-8
    return sizes,ds


def redistribute(sizes,counts,b):
    """Use remaining slots, prioritizing positive-size strata. Zero u stays zero."""
    paid=np.minimum(sizes,counts)
    order=np.argsort(-sizes,axis=-1,kind='stable')
    for j in range(4):
        i=order[...,j,None]
        mask=(np.arange(4)==i)
        paid+=mask*np.minimum(counts-paid,b-paid.sum(-1,keepdims=True))
    assert np.all(paid.sum(-1)==b) and np.all(paid<=counts)
    return paid


class Library:
    def __init__(self,percent,objective='reg',path=LIB):
        assert objective in ('reg','all')
        self.percent=percent
        self.objective=objective
        with np.load(Path(path)/f'{objective}_{percent}.npz') as z:
            self.d=z['d']
            self.weights=z['share']
            self.f=z['f']
            assert np.array_equal(self.f,SCORE[:,:1] if objective=='reg' else SCORE)
        assert self.weights.shape==(99,99,4) and self.d.shape==(99,99,*self.f.shape)
        assert np.allclose(self.weights.sum(2),1.)

    def get(self,counts,b):
        """counts from the opposite fold, integer b on the estimation fold."""
        counts=np.asarray(counts)
        rate=(counts[...,1::2]+.5)/(counts[...,1::2]+counts[...,::2]+1.)
        idx=np.rint(rate*100).astype(int).clip(1,99)-1
        i=idx[...,0];j=idx[...,1]
        w=self.weights[i,j]
        d=self.d[i,j]
        if self.objective=='reg':
            # Extend the chosen orientation weights to all four scores.
            # For each pure orientation, put its entire alternating contrast on that edge.
            orient=edge_weights(self.f,d)/(-1.)
            delta=.5*(C@SCORE).sum(0)
            u=orient*delta
            d=shift(SCORE,u)
        return integer(SCORE,d,w,b)


@dataclass(frozen=True)
class Request:
    ix:np.ndarray
    first:np.ndarray
    order:np.ndarray
    d:np.ndarray
    fallback:bool


def plan(first,budget,rng,library,folds=None):
    n=len(first)
    first=np.asarray(first)
    assert 2<=budget<=n and np.isin(first,np.arange(4)).all()
    if folds is None:folds=np.array_split(rng.permutation(n),2)
    assert np.array_equal(np.sort(np.concatenate(folds)),np.arange(n))
    assert list(map(len,folds))==[(n+1)//2,n//2]
    count=[np.bincount(first[u],minlength=4) for u in folds]
    out=[]
    for j,ix in enumerate(folds):
        b=[(budget+1)//2,budget//2][j]
        size,d=library.get(count[1-j],b)
        log=first[ix]
        fallback=(log<2).all() or (log>=2).all()
        if fallback:order=rng.choice(ix,size=b,replace=False)
        else:
            paid=redistribute(size,count[j],b)
            order=np.concatenate([rng.choice(ix[log==k],size=z,replace=False) for k,z in enumerate(paid)])
        out.append(Request(ix,log,order,d,fallback))
    return out


def estimate(request,answer):
    """Answers give the unseen bit at each selected global index."""
    assert set(answer)==set(np.concatenate([r.order for r in request]))
    n=sum(map(lambda r:len(r.ix),request))
    result=np.zeros(4)
    for r in request:
        known=dict(zip(r.ix,r.first))
        log=np.array([known[i] for i in r.order])
        other=np.array([answer[i] for i in r.order])
        assert np.isin(other,[0,1]).all()
        state=np.where(log<2,2*log+other,2*other+(log%2))
        if r.fallback:
            result+=len(r.ix)*SCORE[state].mean(0)
            continue
        counts=np.bincount(r.first,minlength=4)
        size=np.repeat(counts.reshape(2,2).sum(1),2)
        val=np.zeros(4)
        for ell in range(4):
            if counts[ell]==0:continue
            xy=state[log==ell]
            if not len(xy):
                xy=PAIR[ell]
                assert np.max(np.ptp(SCORE[xy]+SGN[ell]*r.d[xy],axis=0))<1e-8
            val+=.5*counts[ell]/size[ell]*(SCORE[xy]+SGN[ell]*r.d[xy]).mean(0)
        result+=len(r.ix)*val
    return result/n

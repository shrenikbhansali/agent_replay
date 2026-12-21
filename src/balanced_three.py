"""Two three-batch model audits of a fresh panel (study 114).

    out = audit(current, [older, last], np.random.default_rng(1131))
    print(out.fractions, out.cost, out.rounds)
    out.rates(np.stack([english[out.verified], spanish[out.verified]]))

Each callback takes row IDs and returns 1 on a wrong answer. Accepts two
unit-price predecessors, or one predecessor at price two. The aggregate
budget is 50,000. Every last-batch request, even on new rows, is fixed
before revealing outcomes. Inputs must represent reproducible grades.
Both methods can be biased. 'dense' can lose almost all precision on
rare outcomes. No interval routine for either rule is claimed.
"""
from dataclasses import dataclass
from math import isqrt
from fractions import Fraction
import numpy as np

N=50_000
TABLE=((11200,3,35),(14800,4,45),(17800,5,40),(18200,5,50))
CUMULATIVE=(30,54,88,100)
CUT=32


@dataclass(frozen=True)
class Request:
    phase:str
    current:np.ndarray
    previous:np.ndarray


@dataclass(frozen=True)
class Estimate:
    method:str
    component:int
    initial:int
    c:int
    screened:int
    C:int
    capacity:int
    extra:int
    cost:int
    rounds:int
    verified:np.ndarray
    successes:np.ndarray
    total:Fraction
    fractions:np.ndarray

    def rates(self,marks):
        """Estimate n-normalized sums of predetermined finite marks on hits.

        Use the order of self.verified on the last dimension of marks.
        """
        x=np.asarray(marks,dtype=float)
        if x.ndim==0 or x.shape[-1]!=len(self.verified) or not np.isfinite(x).all():
            raise ValueError('Expected finite marks on the verified hits')
        return x.sum(axis=-1)*float(self.total/(max(1,len(self.verified))*N))


def reserve(component,c):
    if component not in range(4):raise ValueError('Unknown component')
    L,zero,a=TABLE[component]
    c=int(c)
    if not 0<=c<=N-L:raise ValueError('Invalid pilot count')
    if c==0:return zero
    return min(L//2,(10*N*c//(N-L+2*c)+isqrt(225*c)+a)//10)


def binary(x,shape):
    y=np.asarray(x)
    if y.shape!=shape or not np.all((y==0)|(y==1)):
        raise ValueError(f'Expected binary errors of shape {shape}')
    return y.astype(bool)


def requests(rng,models=2,method='balanced'):
    if models not in (1,2):raise ValueError('Expected one or two old models with total price two')
    if method not in ('balanced','dense'):raise ValueError('Choose balanced or dense')
    order=rng.permutation(N)
    none=order[:0]
    comp=-1;R=N//3
    if method=='balanced':
        u=rng.integers(100)
        comp=next(i for i,v in enumerate(CUMULATIVE) if u<v)
        R=N-TABLE[comp][0]
    first=yield Request('first',order[:R].copy(),none)
    y=binary(first,(R,))
    c=int(y.sum())
    if comp<0:
        s=N*R//(R+2*c)
        J=(N-s)//2
    else:
        J=reserve(comp,c)
        s=N-2*J
    assert R<=s<=N
    rounds=1
    if s!=R:
        more=yield Request('extend',order[R:s].copy(),none)
        y=np.concatenate((y,binary(more,(s-R,))))
        rounds+=1
    pool=order[:s][y]
    C=len(pool);j=min(C,J)
    idx=rng.choice(pool,j,replace=False) if j<C else pool
    unexpanded=comp>=0 and c<=CUT
    f=(N-s-2*j)//3 if unexpanded else 0
    tail=order[s:s+f].copy()
    prev=np.concatenate((idx,tail))
    cost=s+f+2*(j+f)
    assert len(prev)==j+f and cost<=N
    if j+f:
        new,old=yield Request('finish',tail.copy(),prev.copy())
        z=binary(new,(f,))
        x=binary(old,(models,j+f))
        pick=np.concatenate((np.ones(j,dtype=bool),z))
        x=x[:,pick]
        verified=prev[pick]
        rounds+=1
    else:
        x=np.zeros((models,0),bool);verified=none
    mhat=Fraction(len(verified),1) if unexpanded else Fraction(N*C,s) if j else Fraction(0,1)
    win=np.count_nonzero(~x,axis=1)
    frac=win*float(mhat/(N*max(1,len(verified))))
    assert rounds<=3
    return Estimate(method,comp,R,c,s,C,J,f,cost,rounds,verified,win,mhat,frac)


def audit(current,predecessors,rng,method='balanced'):
    callbacks=list(predecessors)
    state=requests(rng,len(callbacks),method)
    job=next(state)
    while True:
        fresh=current(job.current) if len(job.current) else np.empty(0,dtype=bool)
        if job.phase=='finish':
            old=np.asarray([fn(job.previous.copy()) for fn in callbacks])
            result=fresh,old
        else:result=fresh
        try:job=state.send(result)
        except StopIteration as end:return end.value


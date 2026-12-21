"""Certified design for 50,000 rows with total predecessor price two.

See note 88. This self-contained implementation uses only NumPy and standard
Python. All prices are relative to one Y grade. Both old checkpoints may be
bought at a unit price each, or one at price two. One means incorrect.
No prevalence, calibration grades or previous log are given to the design.
"""
from dataclasses import dataclass
from math import isqrt
import numpy as np

N=50_000
PILOT=6_250
W=2


@dataclass(frozen=True)
class Request:
    phase:str
    current:np.ndarray
    previous:np.ndarray


@dataclass(frozen=True)
class Estimate:
    count:np.ndarray
    rounds:int
    current:int
    verified:int
    H:int
    L:int
    c:int
    h:int
    C:int

    @property
    def fraction(self):
        return self.count/N

    @property
    def cost(self):
        return self.current+W*self.verified


def length(H):
    """Positions remaining when the reservation is set."""
    if not 0<=H<=PILOT:raise ValueError
    if H>250:return N-PILOT
    L=1
    while L**4*PILOT**3<(2*N)**4*(2*int(H)+1)**3:L*=2
    return L


def reserve(L,c):
    """Return the total budget for all predecessors combined."""
    L,c=int(L),int(c)
    if not 0<=c<=N-L:raise ValueError
    if L==N-PILOT:
        b=min(PILOT,W*c)
        j=(N//W*b+PILOT+b-1)//(PILOT+b)
    else:
        extra=isqrt((N//W)*L**2*c//(64*N*N))
        j=min(L//(2*W),c+1+c*L//(N-L)+extra)
    h=W*j
    if not W<=h<L or L>3*(L-h):raise ValueError('impossible reserve')
    return h


def binary(a,shape):
    x=np.asarray(a)
    if x.shape!=shape or not np.all((x==0)|(x==1)):raise ValueError('invalid grade array')
    return x.astype(bool)


def requests(rng,k=2):
    """Generator returning Estimate, powered by external per-wave callbacks.

    Send an error vector of length len(current) for any Y request and
    an error matrix of shape (k, len(previous)) for the final X request.
    The generator never makes an empty request or reuses a bought grade.
    """
    if k not in (1,2):raise ValueError('use one price-two or two price-one predecessors')
    order=rng.permutation(N)
    empty=np.empty(0,np.int64)
    first=yield Request('pilot',order[:PILOT].copy(),empty)
    y=binary(first,(PILOT,))
    H=int(y.sum())
    L=length(H)
    rounds=1
    if N-L>PILOT:
        next_y=yield Request('extend',order[PILOT:N-L].copy(),empty)
        y=np.concatenate((y,binary(next_y,(N-L-PILOT,))))
        rounds+=1
    c=int(y.sum())
    h=reserve(L,c)
    tail=yield Request('screen',order[N-L:N-h].copy(),empty)
    rounds+=1
    positions=np.flatnonzero(np.r_[y,binary(tail,(L-h,))])
    C=len(positions)
    j=min(C,h//W)
    count=np.zeros(k,float)
    if j:
        selected=positions if j==C else rng.choice(positions,size=j,replace=False)
        old=yield Request('verify',empty,order[selected].copy())
        correct=~binary(old,(k,j))
        suffix=selected>=N-L
        # One exact integer numerator and denominator per estimate.
        total=(L-h)*correct[:,~suffix].sum(axis=1)+L*correct[:,suffix].sum(axis=1)
        count=(C*total)/(j*(L-h))
        rounds+=1
    estimate=Estimate(count,rounds,N-h,j,H,L,c,h,C)
    assert 2<=rounds<=4 and estimate.cost<=N
    return estimate


def audit(ask_y,predecessors,rng):
    """Each callback maps an ordered vector of indices to Boolean errors."""
    old=tuple(predecessors)
    gen=requests(rng,len(old))
    try:
        req=next(gen)
        while True:
            if len(req.current):response=ask_y(req.current.copy())
            else:response=[fn(req.previous.copy()) for fn in old]
            req=gen.send(response)
    except StopIteration as stop:
        if not isinstance(stop.value,Estimate):raise RuntimeError('interrupted callback')
        return stop.value

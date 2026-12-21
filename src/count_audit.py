"""Three batches for an absolute RMSE tolerance in counts (study 116).

    result = audit(current, [old1, old2], np.random.default_rng(101), 1)
    print(result.counts, result.cost)

An outcome is 1 on error and 0 on success. Both old error bits are
purchased on the same rows. A single price-two old model is supported.
The panel and budget are each 50,000. 'tolerance' is the minimum *scale*
of the RMSE comparator in cases, either one or five. It is not a promise
about a realized error or a confidence interval. The estimates can be
biased. Every last request is fixed before any part of it is answered.
"""
from dataclasses import dataclass
from math import isqrt
from fractions import Fraction as F
import numpy as np

N=50_000
# Initial length, offset and slope (tenths), two cutoffs.
PLANS={1:(19400,90,10,108,600),5:(17600,280,0,480,2000)}

@dataclass(frozen=True)
class Request:
    phase:str
    current:np.ndarray
    previous:np.ndarray

@dataclass(frozen=True)
class Estimate:
    tolerance:int
    cost:int
    rounds:int
    pilot_count:int
    capacity:int
    screened:int
    observed:int
    fresh:int
    whole:bool
    verified:np.ndarray
    old_correct:np.ndarray
    weight:F
    counts:tuple

    @property
    def fractions(self):
        return np.array([float(z/N)for z in self.counts])

    def extra_binary(self,mark):
        """Estimated number of hits carrying one additional fixed binary mark."""
        binary=bits(mark,self.verified.shape)
        return self.weight*int(binary.sum())


def bits(signal,shape):
    z=np.asarray(signal)
    if z.shape!=shape or not np.all((z==0)|(z==1)):
        raise ValueError(f'Expected a binary array of shape {shape}')
    return z.astype(bool)


def capacity(tolerance,c):
    r,b,d,_,_=PLANS[tolerance]
    if not 0<=c<=r:raise ValueError('Invalid pilot hit count')
    v=10*c+b+isqrt(d*d*c)
    return min((N-r)//2,N*v//(10*r+2*v))


def requests(rng,models=2,tolerance=1):
    if tolerance not in PLANS or models not in (1,2):
        raise ValueError('Expected a tolerance of one or five cases and total old price two')
    r,_,_,cut,stop=PLANS[tolerance]
    order=rng.permutation(N)
    empty=order[:0].copy()
    p=yield Request('first',order[:r].copy(),empty)
    y=bits(p,(r,))
    c=int(y.sum())
    J=capacity(tolerance,c)
    s=N-2*J
    waves=1
    if s>r:
        q=yield Request('extend',order[r:s].copy(),empty)
        y=np.r_[y,bits(q,(s-r,))]
        waves+=1
    pool=order[:s][y]
    C=len(pool)
    chosen=pool if C<=J else rng.choice(pool,J,replace=False)
    whole=c>cut
    f=(2*(J-len(chosen)))//(3 if whole else 1) if c<=stop else 0
    fresh=order[s:s+f]
    old=np.r_[chosen,fresh] if whole else chosen
    price=s+f+2*len(old)
    assert s>=r and price<=N
    if len(old) or f:
        more,x=yield Request('finish',fresh.copy(),old.copy())
        new=bits(more,(f,))
        old_err=bits(x,(models,len(old)))
        waves+=1
    else:
        new=bits([], (0,))
        old_err=np.zeros((models,0),bool)
    keep=np.r_[np.ones(len(chosen),bool),new] if whole else np.ones(len(old),bool)
    verified=old[keep]
    successes=~old_err[:,keep]
    j=len(verified)
    w=F(N*(C+int(new.sum())),(s+f)*j) if j else F(0)
    measures=tuple(w*int(z)for z in successes.sum(1))
    return Estimate(tolerance,price,waves,c,J,s,C,f,whole,verified,successes,w,measures)


def audit(current,predecessors,rng,tolerance=1):
    predecessors=tuple(predecessors)
    plan=requests(rng,len(predecessors),tolerance)
    job=next(plan)
    while True:
        y=current(job.current.copy()) if len(job.current) else np.zeros(0,bool)
        if job.phase=='finish':
            x=(np.array([fn(job.previous.copy())for fn in predecessors]) if len(job.previous)
               else np.zeros((len(predecessors),0),bool))
            response=y,x
        else:response=y
        try:job=plan.send(response)
        except StopIteration as done:return done.value


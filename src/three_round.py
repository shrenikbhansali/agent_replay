"""Three batches, 50,000 cases, total old cost two.

All answers are binary errors, one meaning wrong. Supply a NumPy Generator
and no forecasts, labels or initial log. Give the service a separate query
for every index in a request. Both kinds of index in the third request are
committed before seeing *any* of the answers in that request.

    result = audit(current_callback, [old1_callback, old2_callback],
                   np.random.default_rng(12345))
    print(result.fractions, result.cost)

Each callback takes an integer array of row indices and returns one binary
error per index in the same order. For asynchronous execution, use requests.
A one-predecessor panel is allowed if that model costs two. The count and
uncertainty code in stop_ci.py is for the four-round rule only.
"""
from dataclasses import dataclass
from math import isqrt
from fractions import Fraction
import numpy as np

N=50_000
L=11_250
R=N-L
CUT=900


@dataclass(frozen=True)
class Request:
    phase:str
    current:np.ndarray
    previous:np.ndarray


@dataclass(frozen=True)
class Estimate:
    fractions:np.ndarray
    verified_regressions:np.ndarray
    first_hits:int
    observed_hits:int
    reserved:int
    verified:int
    extra:int
    extra_hits:int
    initial:int
    base:Fraction
    correction:Fraction

    @property
    def cost(self):
        return N-2*self.reserved+2*self.verified+self.extra

    @property
    def rounds(self):
        return 2+int(self.verified+self.extra>0)


def quota(k,initial=4):
    """Number of profiles reserved after k hits in the first batch."""
    k=int(k)
    if initial not in (3,4) or not 0<=k<=R:raise ValueError('Invalid reserve inputs')
    if not k:return initial
    d=R+2*k
    # Multiply by 50*d before the final floor, retaining the exact radical.
    t=max(0,(125-4*k)*d+isqrt(k*(75*d)**2))
    return min((L-1)//2,1+(50*N*k+t)//(50*d))


def extra(k,C,J):
    if not (0<=k<=C and C-k<=L-2*J):raise ValueError('Infeasible hit count')
    return 2*max(J-C,0) if k<=CUT else 0


def weights(k,C,z,initial):
    """Exact coefficients on the verified fraction and on the intercept."""
    k,C,z=int(k),int(C),int(z)
    J=quota(k,initial);s=L-2*J;a=C-k
    G=extra(k,C,J)
    if not 0<=z<=G:raise ValueError('Invalid last response count')
    u=Fraction(N,N-2*J)
    q=C*u
    if k:q-=Fraction(k*(s-a),s)*(u-Fraction(N,N-2*quota(k-1,initial)))
    if not G:return q,Fraction(0)
    def control(r):
        return Fraction(min(10+r,20),20)*(2*(J-r)) if 0<=r<=J-2 else Fraction(0)
    I=Fraction(a,s)
    base=control(C)
    prev=control(C-1) if a else 0
    delta=((1-I)*base+I*prev)*Fraction(z,G)-I*prev
    return q,delta


def binary(v,shape):
    t=np.asarray(v)
    if t.shape!=shape or not np.all((t==0)|(t==1)):
        raise ValueError('Expected binary errors of shape '+str(shape))
    return t.astype(bool)


def requests(rng,models=2):
    if models not in (1,2):raise ValueError('Need one price-two or two unit-price predecessors')
    initial=3 if rng.integers(20)==0 else 4
    order=rng.permutation(N)
    empty=np.empty(0,dtype=np.int64)
    t=yield Request('screen',order[:R].copy(),empty)
    hits=binary(t,(R,))
    k=int(hits.sum())
    J=quota(k,initial)
    s=L-2*J
    t=yield Request('extend',order[R:R+s].copy(),empty)
    later=binary(t,(s,))
    indices=order[:R+s][np.r_[hits,later]]
    C=len(indices);j=min(C,J)
    idx=rng.choice(indices,j,replace=False) if j else empty
    G=extra(k,C,J)
    if j or G:
        current,previous=yield Request('finish',order[R+s:R+s+G].copy(),idx)
        z=int(binary(current,(G,)).sum())
        success=np.count_nonzero(~binary(previous,(models,j)),axis=1)
    else:
        z=0;success=np.zeros(models,dtype=np.int64)
    q,d=weights(k,C,z,initial)
    if not j:assert q==0
    rates=np.asarray([float((q*int(t)/max(1,j)+d)/N) for t in success])
    result=Estimate(rates,success,k,C,J,j,G,z,initial,q,d)
    assert 0<=result.cost<=N
    return result


def audit(current,predecessors,rng):
    """Run callback-based audit. Zero-length blocks are never sent."""
    workers=list(predecessors)
    driver=requests(rng,len(workers))
    wave=next(driver)
    while True:
        y=current(wave.current) if len(wave.current) else np.empty(0,dtype=bool)
        if wave.phase=='finish':
            x=np.asarray([callback(wave.previous.copy()) for callback in workers]) if len(wave.previous) else np.empty((len(workers),0),dtype=bool)
            val=y,x
        else:val=y
        try:wave=driver.send(val)
        except StopIteration as end:return end.value


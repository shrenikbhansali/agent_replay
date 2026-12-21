"""Four batches with a pilot chosen inside the first batch.

Fixed panel of 50,000 rows. A current grade costs one unit. Buy two old
grades costing one each on the same indices, or one old grade costing two.
Each callback takes a NumPy vector of selected row indices and returns a
binary error vector in the same order. True means the model was wrong.

    result = audit(current, [old1, old2], np.random.default_rng(6))
    print(result.fractions, result.cost)

For asynchronous use, drive requests() with .send(response). The first
three batches request the current model. The last asks for predecessor
grades as a matrix of shape (number of predecessors, verified hits).
Do not skip pilot outputs, reorder the results, or discard duplicates
of the same prompt at different positions. This file needs only NumPy.
"""
from dataclasses import dataclass
from math import isqrt
from fractions import Fraction
import numpy as np

N=50_000
W=2
LOOKS=(256,1024,4096,16384)
BATCH=LOOKS[-1]
THRESHOLD=64


@dataclass(frozen=True)
class Request:
    phase:str
    current:np.ndarray
    previous:np.ndarray


@dataclass(frozen=True)
class Estimate:
    fractions:np.ndarray
    successes:np.ndarray
    total:Fraction
    p:int
    H:int
    L:int
    c:int
    h:int
    C:int
    j:int
    verified:np.ndarray

    @property
    def cost(self):return N-self.h+W*self.j

    @property
    def rounds(self):return 3+int(self.j>0)

    @property
    def total_errors(self):return float(self.total)

    def rates(self,marks):
        """Use extra binary marks on the verified hits. Last axis is row.

        This estimates the fraction of *all* rows hitting both conditions
        (current error and marked). Coverage is marginal for fixed marks.
        """
        data=np.asarray(marks)
        if not data.ndim or data.shape[-1]!=self.j:raise ValueError('Wrong number of verified hits')
        check=binary(data,data.shape)
        return check.sum(axis=-1)*float(self.total/(max(1,self.j)*N))


def binary(v,shape):
    a=np.asarray(v)
    if a.shape!=shape or not np.all((a==0)|(a==1)):
        raise ValueError('Expected one binary error for each row in '+str(shape))
    return a.astype(bool)


def pilot(values):
    """Choose a stopping time using only the already paid first batch."""
    first=binary(values,(BATCH,))
    for p in LOOKS:
        H=int(first[:p].sum())
        if H>=THRESHOLD or p==BATCH:return p,H
    raise AssertionError


def length(p,H):
    """Amount still unexamined after round two."""
    p,H=int(p),int(H)
    if p not in LOOKS or not 0<=H<=p:raise ValueError('Invalid pilot')
    v=H+7+isqrt(4*H)
    step=1
    while 16*step*(p+2*v)<2*N*v:step*=2
    d=step*(p+2*v)
    rounded=step*((2*N*v+d-1)//d)
    return min(rounded,33_600,3*(N-p)//4)


def reserve(L,c):
    L,c=int(L),int(c)
    if not 2<L<N-BATCH or not 0<=c<=N-L:raise ValueError('Invalid second batch')
    return 2*min((L-1)//2,1+53*N*c//(52*(N-L)+106*c))


def total(p,H,L,c,h,C):
    """Numerator and denominator of the insertion-corrected count.

    The denominator is independent of C for inversion of the design law.
    """
    p,H,L,c,h,C=map(int,(p,H,L,c,h,C))
    R=N-p
    h0=reserve(L,c-1) if c>H else h
    k,k0=R-h,R-h0
    b,a,s=c-H,C-c,L-h
    assert 0<=b<=R-L and 0<=a<=s and 1<=s<=L
    top=H*k*k0*s+R*((b+a)*k0*s-b*(s-a)*(h-h0))
    return top,k*k0*s


def requests(rng,k=2):
    if k not in (1,2):raise ValueError('One or two predecessors of total price two')
    order=rng.permutation(N)
    empty=np.empty(0,np.int64)
    first=yield Request('pilot',order[:BATCH].copy(),empty)
    first=binary(first,(BATCH,))
    p,H=pilot(first)
    L=length(p,H)
    second=yield Request('extend',order[BATCH:N-L].copy(),empty)
    second=binary(second,(N-L-BATCH,))
    c=int(first.sum()+second.sum())
    h=reserve(L,c)
    third=yield Request('screen',order[N-L:N-h].copy(),empty)
    third=binary(third,(L-h,))
    hits=order[:N-h][np.concatenate((first,second,third))]
    C=len(hits);j=min(C,h//W)
    q=Fraction(*total(p,H,L,c,h,C))
    if j:
        check=hits if j==C else rng.choice(hits,j,replace=False)
        older=yield Request('verify',empty,check.copy())
        successes=(~binary(older,(k,j))).sum(axis=1)
    else:
        check=empty;successes=np.zeros(k,np.int64)
        assert q==0
    rates=np.array([float(q*int(x)/(N*max(1,j))) for x in successes])
    ans=Estimate(rates,successes,q,p,H,L,c,h,C,j,check)
    assert ans.cost<=N
    return ans


def audit(current,predecessors,rng):
    models=tuple(predecessors)
    driver=requests(rng,len(models))
    req=next(driver)
    while True:
        if req.phase=='verify':response=[f(req.previous.copy()) for f in models]
        else:response=current(req.current.copy())
        try:req=driver.send(response)
        except StopIteration as end:return end.value

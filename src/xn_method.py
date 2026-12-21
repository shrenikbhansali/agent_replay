"""The four predeclared acquisition and scoring rules of study 107.

No target key or withheld prediction is available to the planner. Each
call to a generator is one entire feedback batch, also for a mixed wave.
"""
import numpy as np
from fractions import Fraction as F
from math import comb
from dataclasses import dataclass
import three_round
import stopped_audit
from xn import N,SEED,order,ARMS,order_hash

K=N//6+1
LIMIT=N-3*K
EMPTY=np.empty(0,dtype=np.int64)

@dataclass(frozen=True)
class Batch:
    phase:str
    current:np.ndarray
    previous:np.ndarray

class RNG:
    def __init__(self,sid,method):
        self.sid=sid
        self.rng=np.random.default_rng([SEED,2,sid,method])
        self.used=False
    def permutation(self,n):
        assert n==N and not self.used
        self.used=True
        return order(self.sid)
    def choice(self,*a,**kw):return self.rng.choice(*a,**kw)
    def integers(self,*a,**kw):return self.rng.integers(*a,**kw)

def ratio(x):
    v=F(x)
    return [v.numerator,v.denominator]

def summary(method,cost,waves,details,idx,old,q,delta=0):
    j=len(idx)
    assert old.shape==(2,j) and len(np.unique(idx))==j
    found=[int(v) for v in (~old).sum(1)]
    assert (q==0)==(j==0) and cost<=N
    t=[q*v/max(j,1)+delta for v in found]
    return dict(method=ARMS[method],cost=cost,waves=waves,parameters=details,samples=j,order=order_hash(idx),
        successes=found,q=ratio(q),offset=ratio(delta),estimate=[ratio(x) for x in t])


def grouped_count(n,k,limit,blocks,C):
    """Exact conditional mean from complete admissible orderings, no HT fit.

    All costs are positive. Given the last unordered sample, only the
    accumulated cost before its final group can restrict the order.
    """
    assert 1<=blocks and 0<=C<=k*blocks<=n and k*blocks+2*C>limit
    v=(blocks-1)*k
    if not v or min(v,C)<=(limit-v)//2:return F(n*C,k*blocks)
    lo=max(0,C-k);hi=min(v,C,(limit-v)//2)
    assert lo<=hi
    val=comb(v,hi)*comb(k,C-hi)
    a=b=0
    for i in range(hi,lo-1,-1):
        a+=i*val;b+=val
        if i>lo:
            val,res=divmod(val*i*(k-C+i),(v-i+1)*(C-i+1))
            assert res==0 and val>0
    return F(n*a,v*b)


def plan(sid,method):
    rng=RNG(sid,method)
    checked=EMPTY
    old=np.empty((2,0),bool)
    waves=0;paid=0
    if method in (0,1):
        driver=(three_round if method==0 else stopped_audit).requests(rng,2)
        try:
            req=next(driver)
            while True:
                waves+=1
                paid+=len(req.current)+2*len(req.previous)
                assert paid<=N
                cur,prev=yield Batch(req.phase,req.current,req.previous)
                assert cur.shape==req.current.shape and prev.shape==(2,len(req.previous))
                if len(req.previous):
                    checked=req.previous
                    old=prev
                if req.phase=='finish':reply=cur,prev
                elif req.phase=='verify':reply=prev
                else:reply=cur
                req=driver.send(reply)
        except StopIteration as stop:
            result=stop.value
        if method==1:
            attrs=('p','H','L','c','h','C','j')
            q=result.total;delta=0
            assert np.array_equal(checked,result.verified)
        else:
            attrs=('first_hits','observed_hits','reserved','verified','extra','extra_hits','initial')
            q=result.base;delta=result.correction
        assert result.cost==paid and result.rounds==waves
        rec=summary(method,paid,waves,{k:int(getattr(result,k)) for k in attrs},checked,old,q,delta)
        assert [float(F(*t)/N) for t in rec['estimate']]==result.fractions.tolist()
        return rec
    perm=rng.permutation(N)
    count=0;hit=[];admitted=0
    while (method==2 and paid<N) or (method==3 and paid<=LIMIT):
        k=max(1,(N-paid)//3) if method==2 else K
        assert count+k<=N and paid+k<=N
        idx=perm[count:count+k]
        waves+=1
        y,prev=yield Batch('screen',idx,EMPTY)
        assert y.shape==(k,) and not prev.size
        add=int(y.sum())
        count+=k;paid+=k
        if paid+2*add>N:
            assert method==2 and k==add==1
            break
        admitted+=k;paid+=2*add
        hit.extend(idx[y])
    checked=np.asarray(hit,np.int64)
    if method==2:
        assert 0<=N-paid<=1 and count-admitted in (0,1)
        q=F(N*len(checked),admitted)
    else:
        assert method==3 and LIMIT<paid<=N and 1<=waves<=3
        q=grouped_count(N,K,LIMIT,waves,len(checked))
    if len(checked):
        waves+=1
        cur,old=yield Batch('verify',EMPTY,checked)
        assert not cur.size
    assert paid==count+2*len(checked)
    return summary(method,paid,waves,dict(screened=count,admitted=admitted),checked,old,q)


def masks(sid,method,read):
    """read receives both sets of indices together, then returns two arrays."""
    runner=plan(sid,method)
    try:
        request=next(runner)
        while True:
            current,old=read(request)
            request=runner.send((current,old))
    except StopIteration as done:
        return done.value

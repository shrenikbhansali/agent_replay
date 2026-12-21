"""The four policy runners interact with a grade-only batch service."""
import numpy as np
from fractions import Fraction as F
from euro import N,SEED,rows,RULES,idx_hash
import balanced_three as three
import stopped_audit as four

NONE=np.empty(0,dtype=np.int64)

class Shared:
    def __init__(self,sid,band,arm):
        self.pos=rows(sid,band)
        self.stream=np.random.default_rng([SEED,3,sid,band,arm])
        self.seen=False
    def permutation(self,n):
        assert n==N and not self.seen
        self.seen=True
        return self.pos.copy()
    def choice(self,*a,**kw):return self.stream.choice(*a,**kw)
    def integers(self,*a,**kw):return self.stream.integers(*a,**kw)

def ratio(q):
    q=F(q)
    return [q.numerator,q.denominator]

def record(arm,cost,rounds,info,idx,successes,q):
    j=len(idx)
    assert cost<=N and len(successes)==2 and j==len(np.unique(idx))
    assert (j==0)==(q==0)
    successes=list(map(int,successes))
    assert all(0<=v<=j for v in successes)
    return dict(rule=RULES[arm],cost=int(cost),rounds=int(rounds),info=info,j=j,idx=idx_hash(idx),
                q=ratio(q),counts=successes,t=[ratio(q*v/max(1,j))for v in successes])

def run(sid,band,arm,read):
    rng=Shared(sid,band,arm)
    cost=waves=0
    def call(phase,current,prev):
        nonlocal cost,waves
        cost+=len(current)+2*len(prev)
        assert cost<=N and (len(current)or len(prev))
        y,x=read(phase,current,prev)
        assert y.dtype==x.dtype==bool and y.shape==current.shape and x.shape==(2,len(prev))
        waves+=1
        return y,x
    if arm<3:
        driver=four.requests(rng,2) if arm==2 else three.requests(rng,2,RULES[arm])
        req=next(driver)
        while True:
            y,x=call(req.phase,req.current,req.previous)
            reply=(y,x) if req.phase=='finish' else x if req.phase=='verify'else y
            try:req=driver.send(reply)
            except StopIteration as stop:
                z=stop.value
                break
        attrs=(('p','H','L','c','h','C')if arm==2 else ('component','initial','c','screened','C','capacity','extra'))
        assert waves==z.rounds and cost==z.cost
        info={k:int(getattr(z,k)) for k in attrs}
        return record(arm,cost,waves,info,z.verified,z.successes,z.total)
    assert arm==3
    order=rng.permutation(N)
    admitted=offset=0
    hits=[]
    while cost+2*len(hits)<N:
        free=N-cost-2*len(hits)
        k=max(1,free//3)
        idx=order[offset:offset+k]
        y,_=call('screen',idx,NONE)
        offset+=k
        if 2*int(y.sum())+k>free:
            assert k==1 and y[0]
            break
        hits.extend(idx[y])
        admitted+=k
    assert 0<=N-cost-2*len(hits)<=1 and offset-admitted in (0,1)
    selected=np.asarray(hits,dtype=np.int64)
    counts=[0,0]
    if len(hits):
        _,v=call('verify',NONE,selected)
        counts=np.sum(~v,axis=1)
    return record(arm,cost,waves,dict(screened=offset,admitted=admitted),selected,counts,F(N*len(hits),admitted))


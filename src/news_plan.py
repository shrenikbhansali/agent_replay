"""The five policy runners interact with a grade-only batch service."""
import numpy as np
from fractions import Fraction as F
from news import N,SEED,rows,RULES,idx_hash
import balanced_three as three
import stopped_audit as four
import count_audit as one

NONE=np.empty(0,dtype=np.int64)

class Shared:
    def __init__(self,sid,band,arm):
        self.pos=rows(sid,band)
        self.stream=np.random.default_rng([SEED,3,sid,arm])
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
    if arm==4:
        driver=one.requests(rng,2,1)
        req=next(driver)
        while True:
            y,x=call(req.phase,req.current,req.previous)
            try:req=driver.send((y,x)if req.phase=='finish'else y)
            except StopIteration as end:
                z=end.value
                break
        assert waves==z.rounds and cost==z.cost
        info=dict(initial=19400,c=z.pilot_count,screened=z.screened,C=z.observed,capacity=z.capacity,extra=z.fresh,
                  whole=int(z.whole))
        return record(arm,cost,waves,info,z.verified,z.old_correct.sum(1),z.weight*len(z.verified))
    if arm==2:
        # The first three waves are unchanged. In the last wave buy
        # unused current rows simultaneously with old verification.
        driver=four.requests(rng,2)
        req=next(driver)
        while True:
            if req.phase=='verify':
                residual=N-cost-2*len(req.previous)
                assert residual>=0
                _,reply=call(req.phase,rng.pos[cost:cost+residual],req.previous)
            else:
                reply,_=call(req.phase,req.current,req.previous)
            try:req=driver.send(reply)
            except StopIteration as end:
                z=end.value
                break
        if not z.j:call('verify',rng.pos[cost:],NONE)
        assert waves==4 and cost==N
        info={k:int(getattr(z,k))for k in ('p','H','L','c','h','C')}
        info['extra']=z.h-2*z.j
        return record(arm,cost,waves,info,z.verified,z.successes,z.total)
    if arm<2:
        driver=three.requests(rng,2,RULES[arm])
        req=next(driver)
        while True:
            y,x=call(req.phase,req.current,req.previous)
            try:req=driver.send((y,x)if req.phase=='finish'else y)
            except StopIteration as stop:
                z=stop.value
                break
        assert waves==z.rounds and cost==z.cost
        info={k:int(getattr(z,k))for k in ('component','initial','c','screened','C','capacity','extra')}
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


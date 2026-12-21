"""Exact finite-population Bonferroni bands for the paid four-batch audit.

Distribution-free conditional on fixed grades. Inputs contain ONLY the
measured positions and responses. No hidden population total is needed.
"""
from dataclasses import dataclass
import numpy as np
import quota


@dataclass(frozen=True)
class Block:
    n:int         # size of the stratum
    screen:int    # Y queries
    hits:int      # Y errors screened
    verified:int  # uniform old profiles on observed Y errors
    found:tuple   # old successes therein

    def __post_init__(self):
        if not (0<=self.verified<=self.hits<=self.screen<=self.n):raise ValueError('infeasible sample')
        if not self.found or any(not 0<=x<=self.verified for x in self.found):raise ValueError('infeasible audit')


def bounds(blocks,delta=.05,sides=None):
    """Return count endpoints for the selected coordinates and total Y errors.

    Allocation among intervals depends only on the *design* (whether a
    stratum is a Y census), not on which responses came back. A possible
    review census still consumes an error budget for that stratum. Treat
    a fully enumerated pilot separately as an additive exact offset.
    """
    if not 0<delta<1 or not blocks:raise ValueError
    k=len(blocks[0].found)
    if sides is None:sides=tuple(range(k))
    # Calling context fixes the block sizes and screen sizes before the
    # unknown suffix decisions for each branch of the audit.
    count=sum((b.screen<b.n)+len(sides) for b in blocks)
    tail=delta/(2*count)
    result=np.zeros((len(sides)+1,2),np.int64)
    for b in blocks:
        assert len(b.found)==k
        lo=quota.invert(b.n,b.screen,b.hits,tail,True)
        hi=quota.invert(b.n,b.screen,b.hits,tail,False)
        if lo>hi:lo,hi=b.hits,b.n-b.screen+b.hits
        result[-1]+=[lo,hi]
        for i,side in enumerate(sides):
            t=b.found[side]
            a=quota.invert(lo,b.verified,t,tail,True)
            d=quota.invert(hi,b.verified,t,tail,False)
            if a>d:a,d=t,hi-b.verified+t
            result[i]+=[a,d]
    return result


def partition(n,observed,branch):
    """Separate the pilot contribution from unknown strata.

    A trace element is (Request, Y error vector, k x J old error matrix).
    Positions unused in that request give empty arrays with those shapes.
    """
    k=observed[0][2].shape[0]
    a=np.full(n,-1,np.int8)
    b=np.full((k,n),-1,np.int8)
    for req,y,x in observed:
        assert len(y)==len(req.current) and x.shape==(k,len(req.previous))
        assert np.all(a[req.current]<0) and np.all(b[:,req.previous]<0)
        a[req.current]=y;b[:,req.previous]=x
    tested=(b>=0).all(0)
    def summarize(mask):
        keep=mask&tested&(a==1)
        return Block(int(mask.sum()),int((mask&(a>=0)).sum()),int((mask&(a==1)).sum()),
                     int(keep.sum()),tuple(map(int,(b[:,keep]==0).sum(axis=1))))
    def selected(phases):
        mask=np.zeros(n,bool)
        for req,_,_ in observed:
            if req.phase in phases:mask[req.current]=True
        return mask
    offset=np.zeros(k+1,np.int64)
    if branch=='four-pilot':
        prefix=selected(['pilot'])
        known=summarize(prefix)
        assert known.n==known.screen and known.verified==known.hits
        offset[:]=[*known.found,known.hits]
        blocks=[summarize(~prefix)]
    elif branch=='four-sparse':
        prefix=selected(['pilot','extend'])
        blocks=[summarize(prefix),summarize(~prefix)]
    elif branch=='uniform':
        blocks=[summarize(np.ones(n,bool))]
    else:raise ValueError(branch)
    return offset,blocks


def bands(n,trace,branch,delta=.05,sides=None):
    offset,blocks=partition(n,trace,branch)
    ci=bounds(blocks,delta,sides)
    if sides is not None:offset=offset[[*sides,len(offset)-1]]
    return ci+offset[:,None]

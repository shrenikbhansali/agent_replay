"""Designs for prospective covariate audits. Caller receives binary vectors only."""
from time import monotonic
from fractions import Fraction as R
import numpy as np
import assisted_audit as fit
from learned import N,SEED,rows,idx_hash,Fmat,RULES

NONE=np.empty(0,dtype=np.int64)
class Shared:
    def __init__(self,sid,band):
        self.order=rows(sid,band)
        self.g=np.random.default_rng([SEED,3,sid,0])
    def permutation(self,available):
        mask=np.zeros(N,bool)
        mask[available]=True
        ans=self.order[mask[self.order]]
        assert len(ans)==len(available)
        return ans
    def choice(self,*a,**kw):return self.g.choice(*a,**kw)

def run(sid,band,arm,read,X=None):
    started=monotonic()
    cost=waves=0
    api=0.
    def call(phase,current,prior):
        nonlocal cost,waves,api
        cost+=len(current)+2*len(prior)
        assert cost<=N and (len(current)or len(prior))
        waves+=1
        before=monotonic()
        y,x=read(phase,current,prior)
        api+=monotonic()-before
        assert y.dtype==x.dtype==bool and y.shape==current.shape and x.shape==(2,len(prior))
        return y,x
    if X is None:X=Fmat(band)
    rng=Shared(sid,band)
    if arm==0:
        driver=fit.requests(X,rng,2)
        req=next(driver)
        while True:
            reply=call(req.phase,req.current,req.previous)
            try:req=driver.send(reply)
            except StopIteration as end:
                z=end.value
                break
        assert z.cost==cost==N and z.rounds==waves
        info=dict(z.info)
        info.update(draws=idx_hash(z.draws),repeats=z.repeats)
        ids=z.rows[z.hit]
        Z=(z.hit[None,:]&~z.previous).T
        raw=z.total(Z,adjust=False)
        calibrated=z.regressions
        q=R(z.info['D'])+R(z.info['R'],z.info['b'])*R(*z.info['q'])
        rank=z.rank;lo=z.eigen_min
        err=float(np.max(np.abs(z.total(X[z.rows])-X.sum(0))))
        assert err<1e-6
    else:
        assert arm==1
        order=rng.order
        stop=ind=0
        found=[]
        while cost+2*len(found)<N:
            room=N-cost-2*len(found)
            size=max(1,room//3)
            idx=order[ind:ind+size]
            bits,_=call('screen',idx,NONE)
            ind+=size
            if size+2*int(bits.sum())>room:
                assert size==1 and bits[0]
                break
            stop+=size
            found.extend(idx[bits])
        ids=np.asarray(found,dtype=np.int64)
        assert 0<=N-cost-2*len(ids)<=1
        if len(ids):_,old=call('verify',NONE,ids)
        else:old=np.empty((2,0),bool)
        q=R(N*len(ids),stop)
        A=fit.basis(X)
        used=A[order[:stop]]
        G=used.T@used
        lam,V=np.linalg.eigh(G)
        take=lam>1.e-10*lam[-1]
        inv=(V[:,take]/lam[take])@V[:,take].T
        # Normal equations in an orthonormal feature system.
        coeff=inv@(A[ids].T@(~old).T)
        raw=(N/stop)*(~old).sum(1)
        calibrated=raw+(A.sum(0)-(N/stop)*used.sum(0))@coeff
        rank=int(take.sum());lo=float(lam[0]/lam[-1])
        info=dict(admitted=stop,screened=ind)
        err=float(np.max(np.abs((G@coeff-A[ids].T@(~old).T))))
    assert np.isfinite(calibrated).all()
    return dict(rule=RULES[arm],cost=int(cost),rounds=int(waves),info=info,j=len(ids),idx=idx_hash(ids),
            q=[q.numerator,q.denominator],rank=int(rank),low=lo,balance=err,
            raw=raw.tolist(),estimate=calibrated.tolist(),cpu=monotonic()-started-api)

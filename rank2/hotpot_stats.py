"""Pointwise paired inference on the sealed HotpotQA question population."""
import numpy as np
from scipy.stats import t

from rank2.hotpot_panel import SEED
from rank2.hotpot_decision import SIGNS,STAGES

DRAWS=16384


class Cluster:
    def __init__(self,groups):
        self.groups,self.inv,self.size=np.unique(groups,return_inverse=True,return_counts=True)
        self.n=len(groups)
        self.g=len(self.groups)
        assert self.n>=self.g>=2
        self.q=float(t.ppf(.975,self.g-1))

    def totals(self,d):
        x=np.column_stack(list(d.values())).astype(float)
        assert x.shape==(self.n,len(d)) and np.isfinite(x).all()
        S=np.zeros((self.g,len(d)))
        np.add.at(S,self.inv,x)
        return S

    def stats(self,d):
        S=self.totals(d)
        mean=S.sum(0)/self.n
        u=S-self.size[:,None]*mean
        se=np.sqrt((u*u).sum(0)*self.g/(self.g-1))/self.n
        # Exact constants can accrue floating-point error at the 10^-16 scale.
        se[se<1.e-14]=0
        equal=(S/self.size[:,None]).mean(0)
        p=t.sf(np.divide(mean,se,out=np.zeros_like(mean),where=se>0),self.g-1)
        p[se==0]=1.
        return {k:dict(mean=float(m),se=float(s),ci=[float(m-s*self.q),float(m+s*self.q)],
                       equal_component=float(a),p=float(v))
                for k,m,s,a,v in zip(d,mean,se,equal,p)}

    def interval(self,d,draws=DRAWS,seed=SEED):
        S=self.totals(d)
        rng=np.random.default_rng(seed)
        out=np.empty((draws,len(d)))
        q=np.full(self.g,1/self.g)
        for start in range(0,draws,128):
            end=min(draws,start+128)
            resample=rng.multinomial(self.g,q,end-start)
            out[start:end]=(resample@S)/(resample@self.size)[:,None]
        return dict(zip(d,np.quantile(out,[.025,.975],axis=0).T.tolist()))

    def primary(self,d,draws=DRAWS):
        assert list(d)==list(SIGNS)
        out=self.stats(d)
        for k,interval in self.interval(d,draws).items():
            out[k]["resampled"]=interval
        return out


def decisions(primary):
    alive=True
    record=[]
    for i,stage in enumerate(STAGES):
        p=max(primary[k]["p"] for k in stage)
        record.append(dict(stage=i+1,keys=list(stage),p=p,tested=alive,passes=alive and p<.025))
        alive=record[-1]["passes"]
    return record

"""A stand-alone memory for edited or missing preferences. One local draft, one Boolean receipt.

This module has no access to the experimental history, labels or future requests.
Scores are obtained once from public counterfactuals. A person may visit once for as
many requests as needed. All previous commitments remain variables of the matching.
"""
import numpy as np
from itertools import product
from roster_policy import scores,render,force

def normalize(tables):
    work=[np.asarray(z,dtype=np.float64) for z in tables]
    center=[x-x.mean(0)for x in work]
    rms=np.sqrt(sum(np.square(y).sum()for y in center)/sum(y.size for y in center))
    return [y/max(rms,1e-8)for y in center]

def edge_tables(grids,score,templates,penalty):
    """Each returned tensor indexes name, historical record (or absence), current value."""
    n=len(score[0]);records=np.asarray(templates,dtype=int).reshape(-1,len(grids))
    assert len(records)<=n and penalty>0
    result=[]
    for t,g in enumerate(grids):
        hard=records[:,t]
        assert all(0<=v<len(g)for v in hard)
        cost=np.array([[sum(a!=b for a,b in zip(left,right))for right in g]for left in g])*penalty
        real=score[t][:,hard,None]-cost[hard][None,:,:]
        free=(score[t][:,:,None]-cost[None,:,:]).max(1)
        result.append(np.concatenate([real,np.repeat(free[:,None,:],n-len(records),axis=1)],1))
    return result

def first(x,eps=1e-8):
    return int(np.flatnonzero(x>=x.max()-eps)[0])

class Revisable:
    def __init__(self,schemas,records,names,probes,penalty=2.,strategy='joint'):
        if strategy not in ('joint','local'):raise ValueError(strategy)
        self.strategy=strategy
        self.names=list(names)
        self.types=list(schemas)
        self.schemas=schemas
        self.records=records
        self.grids=[list(product(*schemas[t]['options']))for t in self.types]
        self.indices=np.asarray([[g.index(tuple(r[t]))for t,g in zip(self.types,self.grids)]for r in records],int)
        # Only per-service tables are used. Pad the unused joint scorer with a public placeholder.
        default={t:g[0]for t,g in zip(self.types,self.grids)}
        _,tab=scores(schemas,[default]*len(names),self.names,probes)
        self.z=normalize([tab[t]for t in self.types])
        self.table=edge_tables(self.grids,self.z,self.indices,penalty)
        self.initial=np.sum([z.max(axis=2)for z in self.table],axis=0)
        self.W=self.initial.copy()
        self.done=set()
        self.i=None
        self.pending=None
        self.charges=[]

    def begin(self,name):
        if self.i is not None or name in self.done:raise ValueError('end the current visit first, no repeat visitors')
        self.i=i=self.names.index(name)
        self.feasible=[np.ones(len(g),bool)for g in self.grids]
        w=self.W if self.strategy=='joint'else self.initial
        # The other rows never change during this visit. Force each possible old record once.
        self.remainder=force(w[[i]+[u for u in range(len(w))if u!=i]])-w[i]
        self.revise()
        return self.best

    def revise(self):
        self.completions=[np.where(ok[None,:],v[self.i],-np.inf)for v,ok in zip(self.table,self.feasible)]
        w=sum(m.max(1)for m in self.completions)
        self.W[self.i]=w
        total=self.remainder+w
        self.best=total.max()
        self.chosen=first(total)
        self.proposed=[first(m[self.chosen])for m in self.completions]
    def profile(self):
        if self.i is None:raise ValueError('no visitor')
        return {t:list(g[c])for t,g,c in zip(self.types,self.grids,self.proposed)}

    def draft(self,request):
        if self.pending is not None:raise ValueError('receipt due')
        value=render(self.schemas,self.profile(),request)
        t=self.types.index(request['tool'])
        k=self.types[t]
        flags=np.array([render(self.schemas,{k:v},request)==value for v in self.grids[t]])
        self.pending=(t,flags)
        return value

    def receive(self,accepted):
        if type(accepted)is not bool or self.pending is None:raise ValueError('one boolean per pending draft')
        t,flags=self.pending
        after=self.feasible[t]&(flags==accepted)
        if not after.any():raise ValueError('inconsistent receipt')
        self.pending=None
        self.feasible[t]=after
        prev=self.best
        self.revise()
        change=prev-self.best
        assert change>=-1e-6 and (not accepted or change<1e-6)
        if not accepted:self.charges.append(change)
    def finish(self):
        if self.pending is not None or self.i is None:raise ValueError('finish a visit after its last bit')
        resolved=all(x.sum()==1 for x in self.feasible)
        self.done.add(self.names[self.i])
        self.i=None
        return resolved

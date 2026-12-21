"""Given successes and a planner, compute shared priorities, per-key memory and pairwise training weights."""
from pathlib import Path
import sys,os
if sys.version_info[:2]==(3,12):
    p=Path(__file__).resolve().parents[1]/'.skillscipy'
    if p.is_dir():sys.path.insert(0,str(p))
import numpy as np,math,re,itertools
from scipy.sparse import csr_matrix
from collections import Counter,defaultdict
from dataclasses import dataclass
from graph_engine import planner,AREAS,boards
from graph_tasks import hashid,normalize
from skill_pressure import collapse
def features(q):
    z=normalize(q).split()
    word=set(z)
    pivots={a+'|'+b for a,b in zip(z,z[1:])}
    return word|pivots
def represent(archive,queries):
    # IDF and vocabulary from approved past examples only. Extra requests cannot affect other requests.
    vs=[features(q)for q in archive]
    c=Counter(k for v in vs for k in v)
    idx={k:i for i,k in enumerate(sorted(c))}
    weights={k:1.+math.log((len(vs)+1)/(n+1))for k,n in c.items()}
    def transform(sets):
        indices=[];indptr=[0];data=[]
        for r in sets:
            keys=sorted(r&idx.keys())
            if keys:
                v=np.array([weights[k]for k in keys])
                indices.extend([idx[k]for k in keys])
                data.extend((v/np.linalg.norm(v)).tolist())
            indptr.append(len(data))
        return csr_matrix((np.array(data),np.array(indices,int),np.array(indptr)),shape=(len(sets),len(idx)))
    return transform(vs),transform([features(x)for x in queries])
@dataclass
class Address:
    ids:list
    table:dict
    def k(self,u):return self.table[u]
def addresses(store,boards0,num,kind='query'):
    known=list(store)
    assert known
    if num==0:
        return Address([],{u:0 for u in boards0})
    # Hash-ordered random anchors. Never select a query from future data as a prototype.
    ordered=sorted(known,key=lambda u:hashid('memory278|'+u))
    ids=ordered[:min(num,len(known))]
    if kind=='hash':
        return Address(ids,{u:int(hashid('bucket278|'+u),16)%len(ids)for u in boards0})
    assert kind=='query'
    a,b=represent([boards0[u].q for u in ids],[v.q for v in boards0.values()])
    z=(b@a.T).toarray()
    table={u:int(i)for u,i in zip(boards0,z.argmax(1))}
    assert all(table[u]==i for i,u in enumerate(ids))
    return Address(ids,table)
@dataclass
class Problems:
    mode:str
    d:int
    uids:list
    # Every item is a tuple (u, good edge, competing edge), both given as local indices.
    pairs:list
    cases:np.ndarray
    pos:np.ndarray
    neg:np.ndarray
    def flow(self,raw,adr,budget=.5,margin=.5,price=0.,read=0.,R=np.inf,radius=False):
        k=[adr.k(u)for u in self.uids]
        h=self.gaps(raw,margin)
        return collapse(self.pos,self.neg,h,self.cases,k,self.d,budget,price=price,read=read,R=R,radius=radius)
    def gaps(self,raw,margin=.5):
        return np.array([margin+raw[u][v]-raw[u][p]for u,p,v in self.pairs],float)
    def worst(self,h,positive=False):
        # deterministic ties by lower arc index
        vals=np.full(len(self.uids),-np.inf)
        np.maximum.at(vals,self.cases,h)
        w=(h==vals[self.cases]).astype(float)
        denom=np.bincount(self.cases,w,minlength=len(vals))
        if positive:w[h<=0]=0
        return w/denom[self.cases]
    def within(self):
        return 1./np.bincount(self.cases)[self.cases]
    def statistics(self,scores,fit):
        h=self.gaps(scores,0)
        weights=fit.flow
        return dict(pairs=len(h),cases=len(self.uids),active=len(set(self.cases)),
                 miss=len(set(self.cases[h>1.e-8])),ties=len(set(self.cases[h>=-1e-8])),
                 loss=fit.value/len(self.uids),remaining_loss=fit.slack.mean(),changed=len(set(self.cases[weights>1e-7])),
                 nnz=int((weights>1.e-7).sum()),mass=weights.sum(),residual=abs(fit.imbalance).sum(),
                 harness=int((abs(fit.shared)>1e-6).sum()),stored=int((abs(fit.memory)>1e-6).sum()))
def problem(bs,plans,mode):
    pairs=[];case=[];pos=[];neg=[]
    role='nodes'if mode=='node'else'links'
    for ix,(u,r)in enumerate(plans.items()):
        z=r[role];b=bs[u]
        H=planner(b,mode,[v[0]for v in r['nodes']])
        for i,j in H.exchanges(z):
            pos.append(b.ids[i]);neg.append(b.ids[j]);case.append(ix)
            pairs.append((u,i,j))
    assert len(pairs)>0
    m=len(b.names)**2
    return Problems(mode,m,list(plans),pairs,np.array(case,int),np.asarray(pos),np.asarray(neg))
def correct(b,raw,adr,fits):
    v=raw.copy()
    for fit in fits:
        comp=fit.compensate(adr.k(b.uid));v+=comp[b.ids]
    return v
def universes(sets):
    out={}
    for bs in sets:
        assert set(bs).isdisjoint(out)
        out.update(bs)
    return out
def inputs(area,subsets=('stream','dev')):
    return universes([boards(area,s)for s in subsets])

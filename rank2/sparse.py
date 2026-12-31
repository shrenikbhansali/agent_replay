"""Sufficient witnesses for simultaneously preserving every indexed comparison total.

Rotate whole score blocks, either on a single row at zero cost in matching
credits, or on a pair of equal-composition rows with cancelling shifts.
The query budget here limits the number of score *entries changed* per row.
"""
from math import lcm,comb
from functools import lru_cache
from pathlib import Path
import os,json,sys,bisect,hashlib
from collections import defaultdict
import numpy as np
from rank2.utility import utility
from rank2.decision import K,save
from rank2.panel import load

@lru_cache(None)
def weights(t,k):
    d=lcm(*range(1,t+1))
    z=[comb(t-u,k) for u in range(t+1)]
    # Exact integer weights per positive slot in a block of 'a' tied slots
    # beginning at position i. Normalize by d times C(t,k).
    table=tuple(tuple((z[i]-z[i+a])*(d//a) for i in range(t+1-a))
                if a else () for a in range(t+1))
    return d*z[0],table

def options(y,s,k):
    """Return shift, changed slots, utility mass, cut. Offset in P*N units."""
    t=len(y);p=int(sum(y));n=t-p
    norm,w=weights(t,k)
    if not p or not n:return [(0,0,norm*int(bool(p)),0)]
    o=np.argsort(-s,kind='stable')
    a=y[o]
    boundaries=[0]+(np.flatnonzero(np.diff(s[o]))+1).tolist()+[t]
    num=np.r_[0,np.cumsum(a,dtype=np.int64)]
    groups=[(i,j-i,int(num[j]-num[i])) for i,j in zip(boundaries,boundaries[1:]) if num[j]>num[i]]
    res=[]
    for cut in boundaries[:-1]:
        z=sum(g*w[h][(i-cut)%t] for i,h,g in groups)
        pos=int(num[cut])
        res.append(((cut-pos)*p-pos*n,min(cut,t-cut),z,cut))
    return res

def verify(y,s,k,item):
    """Independent exact check for an adopted cut, including all pair credits."""
    shift,cost,z,cut=item
    t=len(s);p=int(y.sum());n=t-p
    o=np.argsort(-s,kind='stable')
    a=y[o];u=s[o]
    assert cut==0 or u[cut-1]>u[cut]
    if not cut:return
    # Weak score groups in descending integer order, translated across one
    # endpoint. Can realize the same order while leaving untouched scores fixed.
    orig=np.unique(u,return_inverse=True)[1].ravel()
    fresh=orig.copy()
    if cut<=t-cut:fresh[:cut]-=t
    else:fresh[cut:]+=t
    assert np.count_nonzero(fresh!=orig)==cost and np.all(np.diff(np.roll(fresh,-cut))<=0)
    def matrix(v):
        return np.sign(v[a==1][:,None]-v[a==0][None,:]).astype(int)
    diff=matrix(fresh)-matrix(orig)
    assert np.all((matrix(fresh)==0)==(matrix(orig)==0))
    moved=np.arange(t)<cut
    assert np.array_equal(diff,2*(moved[a==0][None,:].astype(int)-moved[a==1][:,None]))
    assert diff.sum()==2*shift
    # Any fixed-margin assignment's shift is the same, by the identity above.
    from fractions import Fraction
    v=Fraction(0)
    for r in np.unique(fresh):
        hits=int(np.sum((fresh==r)&(a==1)))
        if hits:
            m=int(np.sum(fresh==r));b=int(np.sum(fresh<=r))
            v+=Fraction(hits*(comb(b,k)-comb(b-m,k)),m)
    assert v*lcm(*range(1,t+1))==z

def operations(allopt,groups,h,sign):
    """Greedy disjoint switches. A lower bound on the achievable range."""
    cand=[]
    for units in groups:
        by=defaultdict(list)
        for r in units:
            init=allopt[r][0][2]
            best={}
            for opt in allopt[r]:
                shift,cost,z,cut=opt
                if cost>h:continue
                gain=sign*(z-init)
                if shift not in best or (gain,-cost)>(best[shift][0],-best[shift][1][1]):
                    best[shift]=(gain,opt)
            for shift,(g,opt) in best.items():
                if shift:by[shift].append((g,r,opt))
                elif g>0:cand.append((g,((r,opt),)))
        for d,a in by.items():
            if d<=0 or -d not in by:continue
            b=sorted(by[-d],reverse=True)
            for g,r,option in a:
                for k,s,other in b:
                    if g+k<=0:break
                    if r!=s:cand.append((g+k,((r,option),(s,other))))
    # Sort by gain. No edge can be activated twice on the same row.
    used=set();out=[]
    for value,op in sorted(cand,reverse=True):
        if any(i in used for i,item in op):continue
        assert sum(z[0] for i,z in op)==0 and all(0<item[1]<=h for i,item in op)
        used.update(i for i,item in op)
        out.append((value,op))
    return out

def path(start,ops,sign):
    v=start;cost=0;count=0
    ans=[(v,0,0,0)]
    for j,(gain,op) in enumerate(ops,1):
        v+=sign*gain;cost+=sum(item[1] for _,item in op);count+=len(op)
        ans.append((v,cost,count,sign*j))
    return ans

def audit(panel,k,caps=(1,2,4,8,64)):
    x=panel.cached()
    n,t,j=x.s.shape
    groups=defaultdict(list)
    for i,y in enumerate(x.y):groups[(str(x.strata[i]),int(y.sum()))].append(i)
    denom=weights(t,k)[0]*n
    base=utility(x.y,x.s,k).mean(0)
    result=dict(k=k,t=t,rows=n,models=x.models,actual=base.tolist(),strata=len(groups),config={})
    moves=defaultdict(list);curves=defaultdict(list);checks=defaultdict(set)
    caps=sorted({min(t//2,q) for q in caps})
    for a in range(j):
        opts=[options(y,s,k) for y,s in zip(x.y,x.s[:,:,a])]
        start=sum(row[0][2] for row in opts)
        assert abs(start/denom-base[a])<1.e-12
        for h in caps:
            changes={}
            table=[]
            for sign in [-1,1]:
                ops=operations(opts,list(groups.values()),h,sign)
                changes[sign]=ops
                for _,op in ops:
                    for i,item in op:checks[a].add((i,item))
                table.extend(path(start,ops,sign))
            unique=sorted(set(table))
            moves[h].append(changes);curves[h].append(unique)
        for i,item in checks[a]:verify(x.y[i],x.s[i,:,a],k,item)
    for h in caps:
        cs=curves[h]
        # A sequence of disjoint bands, one attainable value from *each*
        # judge per band, certifies any assignment of judges to positions.
        ceiling=-1;bands=[];proof=[]
        for level in range(j):
            picked=[]
            for a,c in enumerate(cs):
                i=bisect.bisect_right(c,(ceiling,10**15))
                if i==len(c):break
                picked.append(c[i])
            if len(picked)<j:break
            vals,changed,rows,indices=zip(*picked)
            assert min(vals)>ceiling
            ceiling=max(vals)
            bands.append([min(vals)/denom,ceiling/denom,max(changed),max(rows)])
            proof.append(indices)
        lo=[q[0][0]/denom for q in cs];hi=[q[-1][0]/denom for q in cs]
        win=base.argmax()
        possible=[a for a,v in enumerate(hi) if v>max(w for r,w in enumerate(lo) if r!=a)]
        # Strongest witness obtainable by demoting only the incumbent or
        # improving only one rival. Ignore unverified floating point ties.
        cheaper=[]
        for a,c in enumerate(cs):
            threshold=max(np.delete(base,a))
            v=[(cost,num,abs(i),z/denom) for z,cost,num,i in c if
               (z/denom<threshold-1e-12 if a==win else z/denom>threshold+1e-12)]
            if v:cheaper.append((min(v),a))
        encoded=json.dumps([moves[h],proof],sort_keys=True,separators=(',',':'))
        result['config'][h]=dict(minimum=lo,maximum=hi,certified_winners=possible,
            any_order=len(bands)==j,bands=bands,
            one_model_flip=min(cheaper) if cheaper else None,hash=hashlib.sha256(encoded.encode()).hexdigest())
    result['checked_rotations']=sum(map(len,checks.values()))
    return result

def run(task,role):
    x=load(task,role)
    ks=sorted({K[task],x.y.shape[1]})
    reports={}
    for k in ks:
        r=audit(x,k)
        for h,ans in r['config'].items():
            print(task,role,k,h,'certified',len(ans['certified_winners']),'of',len(x.models),
                'bands',len(ans['bands']),'flip',ans['one_model_flip'],flush=True)
        reports[k]=r
    save(Path(os.environ['RANK_PRIVATE'])/f'{task}_{role}_sparse.json',reports)
if __name__=='__main__':
    for task in sys.argv[1:]:
        for role in ('deployment','selection'):run(task,role)

"""Shared, data-independent operations for direct-solution follow-ups."""
from fractions import Fraction
import json
from math import lcm

import numpy as np
from scipy.stats import t

from rank2 import echo, recognition, hotpot_stats as hs

TAGS=("ms24","o332","q314")
DRAWS=16384
SOLVE=2026123244
EXCLUDE=2026123245
ECHO=2026123246


def weights(groups):
    _,inverse,counts=np.unique(groups,return_inverse=True,return_counts=True)
    return 1./(counts[inverse]*len(counts))


def reliability(groups,y,item=False):
    assert np.isin(y,[0,1]).all() and y.ndim in (2,3)
    z=y if y.ndim==2 else y.sum(2)
    divisor=1 if y.ndim==2 else y.shape[2]
    if item:
        return [Fraction(int(a),len(z)*divisor) for a in z.sum(0)]
    names,inv,size=np.unique(groups,return_counts=True,return_inverse=True)
    den=len(size)*divisor
    counts=np.zeros((len(size),y.shape[1]),dtype=np.int64)
    np.add.at(counts,inv,z.astype(np.int64))
    common=lcm(*map(int,size))
    return [Fraction(sum(int(a)*(common//int(b)) for a,b in zip(row,size)),den*common) for row in counts.T]


def vote(answers,normalize,rates=None):
    """Exact group weights, including any equalities between sums."""
    den=lcm(*(x.denominator for x in rates)) if rates is not None else 1
    freq=([int(x*den) for x in rates] if rates is not None else [1]*answers.shape[1])
    assert len(freq)==answers.shape[1] and min(freq)>=0
    def top(row):
        names=list(map(normalize,row))
        count={}
        for k,v in zip(names,freq):
            count[k]=count.get(k,0)+v
        return names.index(max(count,key=count.get))
    return np.fromiter((top(row) for row in answers),dtype=np.int64,count=len(answers))


def echo_fit(train,test,y,yd,arm,normalize,rates,item=False,related=None):
    def panel(data):
        return echo.Panel(data["scores"][arm],data["direct"][arm],data["answers"],
                          vote(data["answers"],normalize,rates),data["groups"],
                          data["passages"] if arm!="q" else None,related)
    return echo.fit(panel(train),panel(test),yd[arm],y,normalize=normalize,tags=TAGS,
                    weighting="item" if item else "group",quota=.25)


def proposal(test,picks,arm,normalize):
    menu={w:row["learned"] for w,row in picks.items()}
    return recognition.fit(test["scores"]["q"],test["scores"][arm],test["answers"],
                           test["direct"]["q"],test["direct"][arm],
                           menu,normalize=normalize,tags=TAGS)


def _take(y,ids):
    if ids.ndim==1:
        return y[np.arange(len(y)),ids]
    return y[np.arange(len(y))[:,None],ids]


def direct_values(d,picks,y,yd,normalize):
    """Q, B and E direct, calibrated and raw, with an explicit single-solve control."""
    n,k=d["answers"].shape
    assert y.shape==(n,k)
    out={}
    strings=np.array([[normalize(a) for a in row] for row in d["answers"]],dtype=object)
    out["leader"]=y[:,0]
    for arm in yd:
        solves=yd[arm]
        text=np.array([[normalize(a) for a in row] for row in d["direct"][arm]],dtype=object)
        assert text.shape==solves.shape==(n,len(TAGS))
        key="solve/"+arm
        out[key]=solves.mean(1)
        for j,tg in enumerate(TAGS):
            out[key+":"+tg]=solves[:,j]
        out[key+"-leader"]=out[key]-out["leader"]
        for w in (4,k):
            pref=str(w)+"/"
            match=(strings[:,None,:w]==text[:,:,None]).any(2)
            out[pref+key+"/present"]=match.mean(1)
            out[pref+key+"/present_hit"]=(match*solves).mean(1)
            out[pref+key+"/absent_hit"]=((~match)*solves).mean(1)
            for policy in ("max/","full/"):
                name=pref+policy+arm
                nums=_take(y,picks[w][policy+arm])
                out[name]=nums.mean(1)
                out[name+"-solve/"+arm]=(nums-solves).mean(1)
                for j,tg in enumerate(TAGS):
                    out[name+":"+tg]=nums[:,j]
                    out[name+"-solve/"+arm+":"+tg]=nums[:,j]-solves[:,j]
    for w in (4,k):
        pref=str(w)+"/"
        out[pref+"plurality"]=_take(y,vote(d["answers"][:,:w],normalize))
        out[pref+"learned"]=_take(y,picks[w]["learned"])
        for arm in yd:
            out[pref+"solve/"+arm+"-plurality"]=out["solve/"+arm]-out[pref+"plurality"]
            out[pref+"learned-solve/"+arm]=out[pref+"learned"]-out["solve/"+arm]
        for baseline in ("b","q"):
            out["solve/e-"+baseline]=out["solve/e"]-out["solve/"+baseline]
            for policy in ("max/","full/"):
                name=pref+policy
                out[name+"e-"+baseline+"-solve"]=out[name+"e"]-out[name+baseline]-out["solve/e-"+baseline]
    return out


def historical_intervals(rows,groups,seed,*,draws=DRAWS,resample=True):
    g=hs.Cluster(groups)
    S=g.totals(rows)/g.size[:,None]
    mu=S.mean(0)
    se=S.std(0,ddof=1)/np.sqrt(g.g)
    out={k:dict(mean=float(m),se=float(s),ci=[float(m-g.q*s),float(m+g.q*s)])
         for k,m,s in zip(rows,mu,se)}
    if resample:
        # Reuse the same weights across all coordinates, with memory linear
        # in the number of represented source groups times the chunk size.
        key=list(rows)
        reps=np.empty((draws,len(key)))
        rng=np.random.default_rng(seed)
        for start in range(0,draws,256):
            stop=min(draws,start+256)
            w=rng.exponential(size=(stop-start,g.g))
            reps[start:stop]=(w@S)/w.sum(1,keepdims=True)
        for k,v in zip(key,np.quantile(reps,[.025,.975],axis=0).T):
            out[k]["resampled"]=v.tolist()
    return out

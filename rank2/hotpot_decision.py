"""Recorded match rules for the evidence placement trial. Slots 0..15 and 16..24."""
import hashlib
from itertools import product

import numpy as np

from rank2 import hotpot_panel as p
from rank2.hotpot_grade import normalize

SIGNS={
    "I":{"cr8":1,"cr4":-1,"oq8":-1,"oq4":1},
    "D_CR":{"cr8":1,"cr4":-1},
    "D_CR-CQ":{"cr8":1,"cr4":-1,"cq8":-1,"cq4":1},
    "CR-OQ":{"cr8":1,"oq8":-1},
    "CR-solve":{"cr8":1,"solve_r":-1},
    "CR-single":{"cr8":1,"single_o":-1},
    "CR-vote":{"cr8":1,"vote_o":-1},
}
STAGES=(("I",),("D_CR","D_CR-CQ"),("CR-OQ",),("CR-solve","CR-single","CR-vote"))


def order(y):
    """One generator priority, plus the historical O-only single-generator choice."""
    assert y.ndim==3 and y.shape[1:]==(8,2) and len(y)>0 and np.isin(y,[0,1]).all()
    counts=y.sum(axis=0,dtype=np.int64)
    return np.argsort(-counts.sum(1),kind="stable"),int(np.argmax(counts[:,1]))


def labels(d):
    n=len(d["groups"])
    x=np.hstack((d["answers"].reshape(n,16),d["direct"].reshape(n,9)))
    pairs=np.empty(x.shape,dtype=np.int16)
    for i,row in enumerate(x):
        codes={}
        pairs[i]=[codes.setdefault(normalize(s),len(codes)) for s in row]
    return pairs


def score_cube(d):
    # row, judge, generator, mode, judge information
    return np.stack([np.stack([d["scores"][z,t] for t in p.TAGS],1) for z in p.ARMS],-1)


def choose(d,seq,single,*,classes=None):
    """All returned arrays are n x 3. A deterministic answer repeats three times."""
    n=len(d["groups"])
    assert np.array_equal(np.sort(seq),np.arange(8)) and 0<=single<8
    if classes is None:
        classes=labels(d)
    ans=classes[:,2*seq+1]
    votes=(ans[:,:,None]==ans[:,None,:]).sum(2)
    vote=seq[np.argmax(votes,1)]
    out={"vote_o":np.tile((2*vote+1)[:,None],(1,3)),
         "single_o":np.full((n,3),2*single+1)}
    cube=score_cube(d)
    assert cube.shape==(n,3,8,2,3) and np.isfinite(cube).all()
    for b,z in enumerate(p.ARMS):
        out["solve_"+z]=np.tile(16+3*np.arange(3)+b,(n,1))
        for a,g in enumerate(p.MODES):
            for k in (4,8):
                idx=cube[:,:,:,:,b][:,:,:,a][:,:,seq[:k]].argmax(2)
                out[g+z+str(k)]=2*seq[idx]+a
    for g,k in product(p.MODES,"48"):
        same=d["hits"]==2
        assert np.array_equal(out[g+"r"+k][same],out[g+"e"+k][same])
    assert all(v.shape==(n,3) for v in out.values())
    return out


def seal(picks):
    digest=hashlib.sha256()
    for k,a in sorted(picks.items()):
        assert a.dtype.kind in "iu" and a.min()>=0 and a.max()<25
        digest.update(k.encode()+b"\0")
        digest.update(np.ascontiguousarray(a,dtype="u1").tobytes())
    return digest.hexdigest()


def contrast(levels):
    return {k:sum(levels[a]*s for a,s in v.items()) for k,v in SIGNS.items()}


def vector(y):
    n=len(y["answers"])
    return np.hstack([y[k].reshape(n,-1) for k in ("answers","direct")])


def levels(picks,y,by_judge=False):
    yy=vector(y)
    assert yy.shape[1]==25 and np.isfinite(yy).all()
    a={k:yy[np.arange(len(yy))[:,None],ids] for k,ids in picks.items()}
    return a if by_judge else {k:t.mean(1) for k,t in a.items()}


def bounds(picks,classes):
    n=len(classes)
    # The same answer can occupy several slots and policies. One reference
    # string can pay exactly one class, or none. Include the latter explicitly.
    rows=np.arange(n)[:,None]
    arrays={}
    for k,ids in picks.items():
        count=np.zeros((n,26),dtype="<i2")
        np.add.at(count,(rows,classes[rows,ids]),1)
        assert np.all(count.sum(1)==3)
        arrays[k]=count
    out={}
    for key,count in contrast(arrays).items():
        assert (count.sum(1)==0).all()
        out[key]=[float(count.min(1).mean()/3),float(count.max(1).mean()/3)]
    return out


def folds(groups):
    names=set(groups)
    keys={g:hashlib.sha256(("rank2-forecast-0"+str(g)).encode()).hexdigest() for g in names}
    assert len(names)>=5 and len(set(keys.values()))==len(keys)
    ids={g:i%5 for i,g in enumerate(sorted(names,key=keys.get))}
    return np.array([ids[g] for g in groups])


def fit(train,test,history):
    y=history["answers"]
    seq,single=order(y)
    fold=folds(train["groups"])
    sums=dict.fromkeys(SIGNS,0.)
    summary=[]
    for f in range(5):
        ix=fold==f
        priority,leader=order(y[~ix])
        part=p.take(train,ix)
        acts=choose(part,priority,leader)
        scores=contrast(levels(acts,{k:v[ix] for k,v in history.items()}))
        gains={k:float(v.mean()) for k,v in scores.items()}
        for k,v in scores.items():
            sums[k]+=float(v.sum())
        summary.append(dict(n=int(ix.sum()),order=priority.tolist(),single=leader,predictions=gains))
    classes=labels(test)
    picks=choose(test,seq,single,classes=classes)
    hist_actions=choose(train,seq,single)
    hist_levels=levels(hist_actions,history,by_judge=True)
    best={k:int(v.mean(0).argmax()) for k,v in hist_levels.items() if k.endswith("8")}
    receipt=dict(order=seq.tolist(),single=single,tags=list(p.TAGS),systems=list(p.SYSTEMS),
                 predictions={k:s/len(y) for k,s in sums.items()},folds=summary,
                 bounds=bounds(picks,classes),actions=seal(picks),best=best)
    return receipt,picks

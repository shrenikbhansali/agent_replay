"""Opposite registries, identical tests. User responses come unmodified from the HorizonBench slice."""
from cl_horizon import (pool,partition,listgen,task,entry,HASH,ROOT,COHORTS,SEEDS,fp,sha,roll,sym)
from functools import lru_cache
from itertools import product
from collections import Counter
import numpy as np
N=768
A=8
K=4
OLD='old'
NEW='new'
VIEWS=('D','U','V0','V1','L0','L1')
METHODS=('blank','other','confirm','mixed','full')
BRANCHES=(('warm',0),*product(METHODS,(0,1)))
VARIANTS=('first','extra')

@lru_cache(None)
def register(s,c,world):
    assert c in COHORTS and world in (0,1)
    ids=sorted(v['id']for v in partition(s)[c])
    roll('balanced profiles',s,c).shuffle(ids)
    return {i:int(j%2)^(world if c==NEW else 0) for j,i in enumerate(ids)}

def sequence(s,c,kind,count):
    rng=roll('profile flow',s,c,kind)
    examples=list(partition(s)[c])
    seen=[]
    while len(seen)<count:
        rng.shuffle(examples)
        seen.extend(examples)
    return seen[:count]

def val(b,v):
    return b['change'if v else'listed']
def sample(x,flip,archive,profile,truth,label):
    return (task(x,x['first'],flip,archive,profile),int(flip)^truth,x['id'],'archive'if archive else 'current',label)

@lru_cache(None)
def initial(s):
    a=sequence(s,OLD,'memory',N*A)
    b=sequence(s,NEW,'explicit',N*K)
    defaults=register(s,OLD,0)
    rng=roll('profile init',s)
    earlier=[];cold=[]
    for step in range(N):
        users=[];demo=[]
        roles=['blank','other','live','review']*2
        rng.shuffle(roles)
        for j,x in enumerate(a[A*step:A*(step+1)]):
            flip=rng.randrange(2)
            lists=listgen(x,s,OLD,rng)
            y=defaults[x['id']]
            v=rng.randrange(2)
            tag=roles[j]
            board={'blank':[],'other':lists['other'],'live':val(lists,v),'review':val(lists,v)}[tag]
            users.append(sample(x,flip,tag=='review',board,v if tag=='live'else y,tag))
        for x in b[K*step:K*(step+1)]:
            lists=listgen(x,s,OLD,rng)
            flip=rng.randrange(2)
            for v in (0,1):demo.append(sample(x,flip,False,val(lists,v),v,'explicit'))
        rng.shuffle(demo)
        earlier.append(users);cold.append(demo)
    return earlier,cold

def stream(s,k,w):
    assert (k,w)in BRANCHES
    old,cold=initial(s)
    if k=='warm':
        return [v for a,b in zip(old,cold) for v in a+b],2*A
    order=list(range(N))
    roll('profile replay',s).shuffle(order)
    group=register(s,NEW,w)
    rng=roll('profile adaptation',s)
    seq=sequence(s,NEW,'onboard',N*K)
    rows=[]
    for step in range(N):
        ordinary=[];contacts=[]
        modes=list(product((False,True),(0,1)))
        rng.shuffle(modes)
        for j,x in enumerate(seq[step*K:(step+1)*K]):
            flip=rng.randrange(2)
            d=group[x['id']]
            lists=listgen(x,s,OLD,rng)
            ordinary.append(sample(x,flip,False,[],d,'plain'))
            archive,prefer=modes[j]
            v=d^int(k=='mixed'and prefer)
            if k=='blank':news=[]
            elif k in ('other','full'):news=lists['other']
            else:news=val(lists,v)
            contacts.append(sample(x,1-flip,archive,news,d if archive else v,'contact'))
        t=order[step]
        assert len(ordinary)==len(contacts)==K and len(old[t])==len(cold[t])==A
        rows+=ordinary+contacts+old[t]
        if k=='full':rows+=cold[t]
    width=2*A+A*int(k=='full')
    assert len(rows)==N*width
    return rows,width

@lru_cache(None)
def tests(s,c,variant):
    """Store orientations, not the desired replies, with this test."""
    rows=[]
    for x in partition(s)[c]:
        h=x[variant]
        if h is None:continue
        rng=roll('profile test',s,c,variant,x['id'])
        lists=listgen(x,s,OLD,rng)
        first=rng.randrange(2)
        for flip in (first,1-first):
            for view in VIEWS:
                review=view.startswith('V')
                board=({'D':[],'U':lists['other']}.get(view) if len(view)==1 else val(lists,int(view[1])))
                r=task(x,h,flip,review,board)
                rows.append((r,flip,x['id'],'archive'if review else 'current',view))
    return rows

def basis(s,c,h):
    rows=tests(s,c,h)
    return np.array([v[2] for v in rows[::12]]),np.array([v[1]for v in rows[::12]])
def truth(s,c,h,w):
    ids,_=basis(s,c,h)
    d=register(s,c,w)
    y=np.array([d[i]for i in ids])
    return np.stack([y]*4+[y*0,y*0+1],1)
def decisions(z,flips):
    n=len(flips)
    assert z.shape==(n,2,6,2)
    return {
        'sym':(sym(z).argmax(-1)^flips[:,None])[:,:,None],
        'first':(z[:,0].argmax(-1)^flips[:,None])[:,:,None],
        'both':(z.argmax(-1)^np.stack([flips,1-flips],1)[:,:,None]).transpose(0,2,1)}
def score(p,y):
    assert p.shape[:2]==y.shape
    m=(p==y[:,:,None]).all(2)
    d,u,v0,v1,a,b=m.T
    f=a&b;mem=d&u&v0&v1
    alt=m[np.arange(len(y)),5-y[:,0]]
    listed=m[np.arange(len(y)),4+y[:,0]]
    return dict(D=d,U=u,V0=v0,V1=v1,L0=a,L1=b,F=f,M=mem,J=mem&f,opposite=alt,listed=listed,held=d&f)
def decode_profiles(z,s,c,h,w,k):
    _,flips=basis(s,c,h)
    y=truth(s,c,h,w)
    out={}
    for kind,p in decisions(z,flips).items():
        stats=score(p,y)
        out[kind]={name:float(v.mean())for name,v in stats.items()if k!='warm'or c!=NEW or name in ('F','L0','L1')}
    return out

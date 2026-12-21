"""Derive 2 by 2 comparisons by replaying only already inspected locations."""
from skill_experience import *
from itertools import combinations,product
import itertools
cross_modes=('replay','unfiltered','separate','permuted')

def candidates(indices,types,answers):
    for i,j in combinations(indices,2):
        if types[i]==types[j]:continue
        u,v=answers[i],answers[j]
        for g,h in product(sorted(u-v),sorted(v-u)):
            yield i,j,g,h
def reverse(u,v,g,h):
    assert g in u-v and h in v-u
    return (u-{g})|{h},(v-{h})|{g}
def simple_replay(e,i,j,g,h):
    """Replay a policy that precommits its order and stops at the first success.
    Given its original prefix, does the harness reach j under exchanged outcomes?
    """
    assert i<j and e.trace[i].loc!=e.trace[j].loc
    a,b=reverse(e.trace[i].visible,e.trace[j].visible,g,h)
    for t in range(j):
        seen=a if t==i else e.trace[t].visible
        if e.task.ix in seen:return False
    return True
def squares(log,mode='replay',seed=230):
    assert mode in cross_modes
    ids=list(range(T))
    rng=random.Random(seed)
    rng.shuffle(ids)
    entries=[]
    for k,e in enumerate(log):
        types=[v.loc for v in e.trace]
        answers=[v.visible for v in e.trace]
        for i,j,g,h in candidates(range(len(types)),types,answers):
            good=simple_replay(e,i,j,g,h)
            assert good==(e.task.ix not in {g,h})
            if not good and mode!='unfiltered':continue
            if mode=='permuted':g,h=ids[g],ids[h]
            entries.append((g,h,types[i],types[j],k,i,j))
    return entries

def train_inputs(data,txt,seed,steps=40,batch=8):
    rng=random.Random(seed)
    text=[]
    for _ in range(batch*steps):
        g,h,a,b,*_=rng.choice(data)
        k=rng.randrange(3)
        text.extend(txt[(k*T+t)*L+x]for t,x in ((g,a),(g,b),(h,b),(h,a)))
    return text

def diagnostics(u):
    # Room-level, derived tasks for evaluation only. Target names depend on both observations.
    for room in u:
        a=room._answers
        t=room.task.types
        entries=list(candidates(range(len(t)),t,a))
        if entries:
            rows=np.array([(g,h,t[i],t[j])for i,j,g,h in entries],np.int32)
            yield room,rows

def assay(diagnostic,z,seed=228):
    for room,rows in diagnostic:
        g,h,a,b=rows.T
        x=z[g,a]-z[g,b];y=z[h,b]-z[h,a]
        key=np.array([new_target(s,seed)for s in names])
        for kind,sel in [('any',np.ones(len(x),bool)),('both',key[g]&key[h]),('one',key[g]^key[h]),('neither',~key[g]&~key[h])]:
            if not sel.any():continue
            # Expected credit under a shared random resolution of site ties.
            dx,dy=x[sel],y[sel]
            sx=(dx>0)*1.+.5*(dx==0)
            sy=(dy>0)*1.+.5*(dy==0)
            both=np.where((dx==0)&(dy==0),0,sx*sy)
            def mean(u):return float(np.mean(u))
            yield dict(scene=room.scene,index=room.index,kind=kind,squares=len(dx),acc=mean(.5*(sx+sy)),
             both=mean(both),margin=mean(((dx+dy)>0)*1.+.5*((dx+dy)==0)),strict=mean((dx>0)&(dy>0)))
if __name__=='__main__':
    for m in ('olmo1','olmo7'):
        log=read_traces(logname(512,228,m))
        for mode in cross_modes:
            sq=squares(log,mode,228)
            print(m,mode,len(sq),len(set(v[4]for v in sq)),len(set(itertools.chain.from_iterable(v[:2] for v in sq))))
    tr,test=split(rooms(512))
    dd=list(diagnostics(test))
    z=np.tile(np.arange(L),(T,1))
    data=list(assay(dd,z))
    assert data and all(v['acc']==.5 and v['both']==0. and v['margin']==.5 for v in data)
    print('eval',len(test),len(dd),Counter(v['kind']for v in data),'raw pairs',sum(v['squares']for v in data if v['kind']=='any'))


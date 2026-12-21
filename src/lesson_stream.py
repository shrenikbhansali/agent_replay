"""Sealed source training streams. Public task vs simulator separation."""
from skill_search import (ROOT,DST,Task,Room,Seen,rank,ghash,load,names,T,L,new_target,memory,
                          table,norm,sha,shuffled,ti)
from skill_folds import SEEDS,partition
from skill_experience import export,restore
from lesson_flow import topology,order_flow,flat,margins,sample,expected,additive,optimize
import numpy as np,json,math

ROUNDS=3
WIDTH=384
PROGRAMS=('uniform','charge','anti','need','busy','greedy','greedy_mem','random','table')
def streamfile(seed):return DST/f'stream235_{seed}.json'
def freeze():
    from skill_search import rooms
    x=rooms()[512:]
    for s in SEEDS:
        tr,te=partition(x,s)
        src=tr[:ROUNDS*WIDTH]
        assert len(src)==ROUNDS*WIDTH
        records=[dict(text=r.task.initial,replies=[sorted(ans)for ans in r._answers])for r in src]
        target=streamfile(s)
        if target.exists():assert records==load(target)
        else:target.write_text(json.dumps(records,separators=(',',':')))
        print(s,len(src),len(set(t.scene for t in src)),sha(target))
class Simulator:
    def __init__(self,d):
        self.task=Task.parse(d['text'])
        self._answers=tuple(frozenset(ans)for ans in d['replies'])
    def run(self,order):return Room.run(self,order,5)
def source235(s):
    records=[Simulator(d)for d in load(streamfile(s))]
    assert len(records)==ROUNDS*WIDTH and not any(new_target(r.task.name,s)for r in records)
    return records
def sigmoid(x):
    return 1./(1.+np.exp(-np.clip(x,-60.,60.)))
def blend(z,counts,phase,beta=32.):
    """Convert an updated model to an occupancy belief, pooling with measured evidence."""
    pos,seen=counts
    if phase==0:
        # One normalized unit per row over an initially sparse default distribution.
        assert not seen.any()
        model=sigmoid(-3.75+norm(z))
    else:model=sigmoid(z)
    return (pos+beta*model)/(seen+beta)
def propose(task,p,counts,seed,mode):
    """Controller. This function only receives public state."""
    assert mode in PROGRAMS
    pos,seen=counts
    pop=pos.sum(axis=0)
    h=task.ix
    if mode in ('table','greedy_mem')and seen.any():
        p=sigmoid(table(pos,seen))
    if mode=='random':p=np.zeros_like(p)
    ranking=rank(task,p,seed)
    ix=ranking[:5]
    n=len(ix)
    ways=flat(n)
    if mode in ('uniform','table','random'):return ranking,ways
    if mode in ('greedy','greedy_mem'):return ranking,order_flow([range(n)])
    q=p[:,[task.types[a]for a in ix]]
    w=(np.arange(T)!=h)*1.
    if mode=='need':w/=np.sqrt(1+pos.sum(1))
    w/=w.sum()
    masks,bit,member,d,s,a,t=topology(n)
    if mode=='busy':
        values=additive(q[h],w@q)
    else:
        miss=np.prod(np.where(member[None,:,:],1-q[:,None,:],1.),axis=2)
        v=-w@miss
        values=np.zeros_like(ways)
        values[s,a]=miss[h,s]*(v[t]-v[s])
        if mode=='anti':values*=-1.
    f=optimize(values,keep=.1)
    assert abs(margins(f)-margins(ways)).max()<1e-10
    return ranking,f

def collect(stream,p,counts,seed,mode,phase):
    out=[];record=[]
    g=np.random.default_rng([235,seed,phase])
    for i,room in enumerate(stream):
        idx,flow=propose(room.task,p,counts,seed,mode)
        draws=g.uniform(size=5)
        elements=sample(flow,draws)
        order=[idx[j]for j in elements]+idx[5:]
        ep=room.run(order)
        out.append(ep)
        m=len(ep.trace)
        parent=sum(1<<j for j in elements[:m-1])
        action=elements[m-1]
        f=flow[parent,action]
        assert f>0.
        record.append(dict(log=export(ep),top=idx[:5],latent=list(elements),edge=[parent,action,float(f)],
                           path=ghash(flow.tobytes().hex())))
    return out,record
def training(log,seed,phase,steps=40,batch=32):
    # Class-balanced case-control windows from all paid observations so far.
    hits=[];miss=[]
    for ep in log:
        # Make the gradient insensitive to the order within an exposed set.
        for v in sorted(ep.trace,key=lambda e:e.index):
            hits.extend(t*L+v.loc for t in sorted(v.visible))
            miss.extend(t*L+v.loc for t in range(T)if t not in v.visible)
    rng=np.random.default_rng([235,seed,phase,98])
    label=np.arange(steps*batch)%2
    ids=np.where(label,rng.choice(hits,len(label)),rng.choice(miss,len(label)))
    ids+=rng.integers(3,size=len(ids))*T*L
    return ids,label,math.log(len(hits)/len(miss))
if __name__=='__main__':freeze()

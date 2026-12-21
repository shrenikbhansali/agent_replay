"""Per-inspection interface and simple policies. No simulator metadata is an input to the policy."""
from dataclasses import dataclass
from collections import Counter
from pathlib import Path
from functools import lru_cache
import json,hashlib,re,csv,random
import numpy as np
from skill_rooms import list_places,ghash
from skill_nouns import ROOT,DST,VOC,EXCLUDE
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def load(f):return json.loads(Path(f).read_text())
vocab=load(VOC)
names=list(vocab['target'])
locations=list(vocab['location'])
T,L=len(names),len(locations)
ti={t:i for i,t in enumerate(names)}
li={l:i for i,l in enumerate(locations)}
NAMES=set(names)
LOCS=set(locations)
def target_of(s):
    goal=s.split('Your task is to: ')[1].strip().lower().strip('.')
    words=goal.split()
    subject=next((v for v in words if v in ti),None)
    assert subject not in EXCLUDE and subject in ti,(subject,goal)
    return subject,goal

@dataclass(frozen=True)
class Task:
    initial:str
    places:tuple
    name:str
    types:tuple
    @property
    def ix(self):return ti[self.name]
    @classmethod
    def parse(cls,s):
        target,goal=target_of(s)
        places=tuple(list_places(s))
        types=tuple(li[p.split()[0]]for p in places)
        assert len(places)==len(set(places))>0
        return cls(s,places,target,types)

@dataclass(frozen=True)
class Seen:
    index:int
    loc:int
    visible:frozenset
    hit:bool

def visible(text):
    assert 'you see ' in text.lower(),text
    x=text.lower().split('you see ')[-1]
    values=re.findall(r'\b([a-z0-9]+) \d+\b',x)
    assert values or 'nothing' in x
    return frozenset(ti[v]for v in values if v in ti)

@dataclass(frozen=True)
class Episode:
    task:Task
    trace:tuple
    @property
    def success(self):return bool(self.trace and self.trace[-1].hit)
    @property
    def cost(self):return len(self.trace)+int(not self.success)

class Room:
    def __init__(self,row):
        assert 'error'not in row,(row['index'],row.get('error'))
        self.task=Task.parse(row['initial'])
        self.scene=row['scene']
        self.index=row['index']
        self.uid=row['episode']
        seen=[]
        step=iter(row['commands'])
        for p in self.task.places:
            a,res,won=next(step)
            assert not won and a=='go to '+p
            if res=='Nothing happens.':
                a,res,won=next(step)
                assert not won and a=='examine '+p
            if 'closed' in res.lower():
                a,res,won=next(step)
                assert not won and a=='open '+p
            assert p in res.lower()
            seen.append(visible(res))
        assert next(step,None)==None
        self._answers=tuple(seen)

    def run(self,ranking,limit=5):
        # A ranking is committed before the first observation. Expose exactly the prefix paid for.
        assert sorted(ranking)==list(range(len(self.task.types)))
        out=[]
        for ix in ranking[:limit]:
            answer=self._answers[ix]
            out.append(Seen(ix,self.task.types[ix],answer,self.task.ix in answer))
            if out[-1].hit:break
        return Episode(self.task,tuple(out))

def dumpcsv(path,rows):
    rows=list(rows)
    with Path(path).open('w',newline='')as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader();out.writerows(rows)

def rows(n=None):
    records=[]
    for i in range(8):
        f=DST/'census'/f'train_{i}of8_{7791264+i}.jsonl'
        if n is None:
            z=load(f.with_suffix('.json'))
            assert z['sha']==sha(f) and not z['errors']
        with f.open()as src:
            for j,v in enumerate(src):
                if n is not None and 8*j+i>=n:break
                line=json.loads(v)
                assert line['index']==j*8+i
                records.append(line)
    records.sort(key=lambda x:x['index'])
    assert (n is None or len(records)==n)and all(i==v['index']for i,v in enumerate(records)),len(records)
    assert len({v['episode']for v in records})==len(records)
    return records
def rooms(n=None):return [Room(x)for x in rows(n)]
def holdout(scene,seed=228):return int(ghash(f's{seed}.{scene}')[:8],16)%4==0
def new_target(name,seed=228):return int(ghash(f'g{seed}.{name}')[:8],16)%3==0
def split(universe,seed=228):
    train=[r for r in universe if not holdout(r.scene,seed)and not new_target(r.task.name,seed)]
    test=[r for r in universe if holdout(r.scene,seed)]
    assert not set(r.scene for r in train)&set(r.scene for r in test)
    return train,test
@lru_cache(None)
def raw_prior(model):
    tag=dict(olmo1=7791210,olmo7=7791211,olmo13=7791212)[model]
    d=ROOT/'runs'/f'skills_prior_{model}_{tag}'
    z=load(d/'complete.json')
    assert z['vocab']==sha(VOC) and z['score']==sha(d/'prior.npy')
    assert z['prompt']==sha(ROOT/'src/skill_nouns.py')and not z['counts']['steps']
    return np.load(d/'prior.npy')
def prior(model):return raw_prior(model).mean(axis=0).astype('float64')
@lru_cache(20000)
def shuffled(task,seed=228):
    a=list(range(len(task.types)))
    random.Random(ghash(task.initial+str(seed))).shuffle(a)
    return tuple(a)
def rank(task,z,seed=228):
    x=z[task.ix]
    return sorted(shuffled(task,seed),key=lambda i:-x[task.types[i]])
def interact(U,z,seed=228,k=5):
    return [room.run(rank(room.task,z,seed),k)for room in U]

def memory(log,how='all',repeats=1):
    pos,seen=np.zeros((2,T,L))
    for ep in log:
        for v in ep.trace:
            if how=='all':
                for j in v.visible:pos[j,v.loc]+=1
                seen[:,v.loc]+=1
            elif how=='task':
                pos[ep.task.ix,v.loc]+=int(v.hit)
                seen[ep.task.ix,v.loc]+=1
            elif how=='incidental':
                for j in v.visible:
                    if j!=ep.task.ix:pos[j,v.loc]+=1
                seen[:,v.loc]+=1;seen[ep.task.ix,v.loc]-=1
            else:raise ValueError(how)
    assert (seen>=pos).all()and (pos>=0).all()
    return pos*repeats,seen*repeats
def table(pos,seen):
    # Beta smoothing toward each goal's pooled observed frequency.
    mean=(pos.sum(1,keepdims=True)+1)/(seen.sum(1,keepdims=True)+12)
    p=(pos+10*mean)/(seen+10)
    return np.log(p)-np.log1p(-p)
def norm(z):
    return (z-z.mean(1,keepdims=True))/(z.std(1,keepdims=True)+1e-8)
def summary(episodes):
    return dict(n=len(episodes),first=np.mean([e.trace[0].hit for e in episodes]),
                success=np.mean([e.success for e in episodes]),loss=np.mean([e.cost for e in episodes]))


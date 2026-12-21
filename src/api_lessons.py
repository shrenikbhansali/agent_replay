"""Deterministic self-training and retrieval with immutable source logs."""
from api_data import ROOT,read,sha,fn,dump
from api_bank import bankfile
from api_plan import planfile,words
from api_prompts import EXAMPLES
from collections import defaultdict
import numpy as np
METHODS=('base','page','bare','mix','pair','other','pairbare','pairpage')
def loadlog(m):
    data=read(fn('train','tasks'));pages=read(fn('train','pages'))
    bank=read(bankfile(m))
    examples={k:dict(q=x['q'],name=x['name'],arg=bank[k]['page'])for k,x in data.items()
              if 'page'in bank.get(k,{})}
    assert len(examples)>=64
    return examples,pages
def curriculum(examples,pages,method,n,seed):
    if method=='base':return [],[]
    keys=list(examples)
    rng=np.random.default_rng(seed)
    ids=np.concatenate([rng.permutation(len(keys))for _ in range(1+(n-1)//len(keys))])[:n]
    episodes=[];trace=[]
    for u in ids:
        k=keys[u];x=examples[k]
        while True:
            k2=keys[rng.integers(len(keys))];z=examples[k2]
            if z['name']!=x['name']:break
        show,duo,place=rng.integers(2,size=3)
        show=method in ('page','pairpage')or(method in ('mix','pair','other')and bool(show))
        duo=(method in ('pair','pairbare','pairpage','other')and bool(duo))
        p=pages[x['name']]if show else None
        q=x['q']if not duo else ' '.join([x['q'],z['q']]if place else[z['q'],x['q']])
        if method=='other':q=q.replace(x['q'],'[unavailable]')
        episodes.append(((q,x['name'],p),dump(x['arg'])))
        trace.append([k,k2 if duo else '',show,int(place)])
    return episodes,trace
def retrieval(examples):
    groups=defaultdict(list)
    for i,(k,v)in enumerate(examples.items()):
        groups[v['name']].append((set(words(v['q'])),i,k,v))
    def choose(q,name):
        t=set(words(q))
        def score(x):return (len(x[0]&t)/(1+len(x[0])**.5),x[1])
        best=sorted(groups.get(name,[]),key=score)[-2:]
        rows=[(v['q'],v['name'],None,v['arg'])for a,i,k,v in best]
        return list(EXAMPLES[:2-len(rows)])+rows
    return choose
def evaluation(a,examples):
    split=a.split
    f=fn(split,'tasks');g=fn('all','pages');h=planfile(split)
    data=read(f);pages=read(g);raw=read(h)
    assert sha(f)==raw['tasks']
    plan=raw['plan']
    assert list(data)==list(plan)
    memory=retrieval(examples)
    for view in a.views:
        for mode in ('page','bare'):
            reqs=[]
            for u,x in data.items():
                for j in plan[u]['picks']:
                    name=x['tools'][j]
                    p=pages[name]if mode=='page'else None
                    ex=memory(x['q'],name)if view=='recall'else None
                    reqs.append((f'{u}-{j}',(x['q'],name,p,ex)))
            yield view+'_'+mode,reqs
def hashes(m,split):
    return {p.name:sha(p)for p in (bankfile(m),fn('train','tasks'),fn('train','pages'),planfile(split),
         fn(split,'tasks'),fn('all','pages'))}

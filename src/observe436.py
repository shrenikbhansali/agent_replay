"""Use only first views in actually completed native trajectories."""
from native435 import ROOT,HERE,PUB,BOOT,VOC,SEED,Task,ti,li,T,L,ghash,read,write,sha,np,bootstrap,prior,files
from skill_search import visible,Episode,Seen
from skill_experience import draw_pairs
from types import SimpleNamespace as NS
from dataclasses import dataclass
import collections,sys,os
def scripts():return files()+[ROOT/'src'/k for k in ('observe436.py','skill_experience.py')]+[ROOT/'notes'/'436_native_policy.md']
def first_views(initial,rec):
    t=Task.parse(initial)
    assert rec['status']['win']and rec['log'][-1][2]and not any(w for _,_,w in rec['log'][:-1])
    keys={x:j for j,x in enumerate(t.places)}
    seen=set();steps=[];cost=[]
    loc=None;start=None
    for h,(cmd,msg,won)in enumerate(rec['log']):
        if cmd.startswith('go to '):
            loc=keys[cmd[6:]]
            start=h
        elif cmd.startswith('examine ')or cmd.startswith('open '):
            name=keys[cmd.split(' ',1)[1]];assert loc==name
            if start is None:start=h
        else:
            start=None
            continue
        if 'you see 'in msg.lower()and loc not in seen:
            c=h-start+1;assert c in (1,2,3)
            vals=visible(msg)
            steps.append(Seen(loc,t.types[loc],vals,t.ix in vals))
            seen.add(loc);cost.append(c);start=None
    assert len(seen)>0 and any(v.hit for v in steps)
    return Episode(t,tuple(steps)),cost
def exposures(q,wins):
    ids=list(wins)
    es=[];cost=[]
    for u in ids:
        e,c=first_views(q['text'][u],wins[u]);es.append(e);cost.append(c)
    # This use of draw_pairs depends only on visited observations. A trajectory may
    # have visited more than one location after locating the requested item.
    pairs=draw_pairs(es,'all',SEED)
    for g,i,j,k,x,y in pairs:
        u,v=es[k].trace[x],es[k].trace[y]
        assert u.loc==i and v.loc==j and i!=j and g in u.visible and g not in v.visible
    return NS(ids=ids,log=es,cost=cost,pairs=pairs)
def summary(b):
    return dict(n=len(b.log),views=sum(map(len,b.cost)),commands=sum(map(sum,b.cost)),targets=len({e.task.ix for e in b.log}),
        pairs=len(b.pairs),goals=len({p[0]for p in b.pairs}),own=sum(p[0]==b.log[p[3]].task.ix for p in b.pairs),
        locations=len({v.loc for e in b.log for v in e.trace}))
if __name__=='__main__':
    q,z=bootstrap();v=exposures(q,z)
    print('approved',len(q['boot']),summary(v))


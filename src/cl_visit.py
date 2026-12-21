"""Ordered visits in a service with 20 synthetic customers. Public templates carry no identifiers."""
from cl_calls import *
from cl_calls_build import inventory
from cl_delta import roll
from cl_delta_report import DEST,save,grouped
from cl_blind import partition,pop_dp,enc
from profile_memory import combinations_for
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
import math,json
PANEL=DEST/'visits'
ORDERS=32
REPEATS=8
MEASURE=('initial','shuffle','familiar','fresh')

@lru_cache(None)
def public(s):
    schema=fetch(s,'schema')
    people=fetch(s,'people')['primary']
    roster=sorted(inventory()['profiles'],key=fp)
    assert len(roster)==len(people)==20 and len({fp(p)for p in roster})==19
    assert all(set(v)==set(BASE)for v in roster)
    grid=[combinations_for(schema[t])for t in BASE]
    index=np.array([[g.index(tuple(p[t]))for t,g in zip(BASE,grid)]for p in roster],np.int32)
    tasks=fetch(s,'test')
    visits=[[q for q in tasks if q['cohort']=='primary'and q['user']==i]for i in range(B)]
    assert all(len(t)==64 and {q['name'] for q in t}=={people[i]}for i,t in enumerate(visits))
    def generic(row):return {k:v for k,v in row.items()if k not in ('user','name','prompt')}
    queries=[generic(q)for q in visits[0]]
    assert all([generic(q)for q in t]==queries for t in visits)
    key=np.array([BASE.index(q['tool'])for q in queries],np.int32)
    assert all(sum(v==a and q['kind']=='implicit'for v,q in zip(key,queries))==8 for a in range(4))
    parts=[];local=[]
    for q,a in zip(queries,key):
        k=q['tool']
        actions=[compact(call(q,schema,v))for v in grid[a]]
        assert all(execute(q,schema,x)is not None for x in actions)
        values=[actions[r[a]]for r in index]
        assert len(set(values))<=9
        parts.append(partition(values))
        local.append(partition(actions))
    assert all(len(p)==1 for q,p in zip(queries,parts)if q['kind']=='explicit')
    equiv=[int(np.bitwise_and.reduce(enc(parts,B)[:,i]))for i in range(B)]
    assert sorted([w.bit_count()for w in equiv])==[1]*18+[2]*2
    for i in range(B):
        assert equiv[i]==sum(1<<j for j in range(B)if fp(roster[i])==fp(roster[j]))
    return dict(roster=roster,names=people,schema=schema,queries=queries,key=key,grid=grid,
                index=index,parts=parts,local=local,equiv=equiv)

def assignment(s,h):
    # Private, only for simulating the outcome bit and verification in the evaluator.
    names=fetch(s,'people')['primary']
    actual=fetch(s,'truth')['initial'][h];v=public(s)
    assert len(names)==len(actual)==20
    ids=defaultdict(list)
    for j,row in enumerate(v['roster']):ids[fp(row)].append(j)
    taken=[ids[fp(u)].pop(0)for u in actual]
    assert sorted(taken)==list(range(B))
    return np.array(taken,dtype=np.int32)
def schedules(s):
    for j in range(ORDERS):
        rng=roll('208 requests',s,j)
        queries=rng.sample(range(64),64)
        rng=roll('208 arrival order',s,j)
        order=np.array([rng.sample(range(B),B)for _ in range(REPEATS)],dtype=np.int32)
        yield j,queries,order
def separate_optimum(pub,queries):
    cost=0
    for a,g in enumerate(pub['grid']):
        rules=[pub['local'][q]for q in queries if pub['key'][q]==a]
        counts=np.bincount(pub['index'][:,a],minlength=len(g))
        cost+=pop_dp(counts.tolist(),rules,True)
    return cost/B
def verdicts(pub,qidx):
    # Cartesian menu identifiers suffice, even when the same resource is never used again.
    return [pub['parts'][i]for i in qidx]


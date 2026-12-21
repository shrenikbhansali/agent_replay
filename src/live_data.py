"""Stream, feedback and independent score packing for 286."""
import numpy as np
from pathlib import Path
from agent_signals import inputs
from graph_engine import boards,AREACODES,references,scores
from graph_public import text,paths,load
from graph_store import AREAS,lexical,mixed,collect,verify_only,tx,ROOT,OUT,sha,read,write,part
from graph_tasks import hashid
from collections import Counter
from functools import lru_cache
from dataclasses import dataclass
NOTE=ROOT/'notes/286_live_pre.md'
PINS=('live_data','live_policy','live_train','rule_fit','rule_program','compiled_rules','archive_fit',
       'agent_signals','skill_pressure','graph_store','graph_engine','graph_public','graph_tasks','graph_split',
       'graph_baseline','solver_data','profile_schedule','graph_train','profile_run','profile_io','skill_prior','api_bank','graph_cycles','short_walks','skill_nouns')
def codes():return [ROOT/'src'/f'{s}.py'for s in PINS]+[NOTE,ROOT/'notes/285_program_pre.md']
def label(a):return f'g286_{a.model}_{a.area}_{a.practice}_{a.serve}_{a.seed}_{a.tag}'
def files(a):return paths(AREACODES[a.area])+[part(AREACODES[a.area],'stream','y'),part(AREACODES[a.area],'stream','wiring')]
def blocks(bs,k=4):
    ids=list(bs)
    parts=[{ids[i]:bs[ids[i]]for i in v}for v in np.array_split(np.arange(len(ids)),k)]
    assert all(parts) and [u for part0 in parts for u in part0]==ids
    return parts
def original(m,a,b0):
    area=AREACODES[a]
    bank=scores(m,area)
    return {u:bank['stream',u]for u in b0}
def start(area,group,v):
    return {u:mixed(v[u],lexical(b,area))for u,b in group.items()}
def required(b,plan=None,full=False):
    l=len(b.menu)
    if full:return [(i,j)for i in range(l)for j in range(l)]
    picked=[i for i,_ in plan['nodes']]if plan else list(range(l))
    return b.slots()+b.slots(picked,typed=True)
def locate(bs,subset,plans=None,full=False):
    for u in subset:
        for e in required(bs[u],None if plans is None else plans[u],full):
            yield u,e
def unpack(bs,subset,packed,plans=None,full=False):
    d={u:np.full(bs[u].ids.shape,np.nan)for u in subset}
    assert packed.ndim==1 and np.isfinite(packed).all()
    count=0
    for i,(u,e)in enumerate(locate(bs,subset,plans,full)):
        d[u][e]=packed[i];count+=1
    assert count==len(packed)==sum(np.isfinite(q).sum()for q in d.values())
    return d
def pack(bs,subset,d,plans=None,full=False):
    z=np.array([d[u][e]for u,e in locate(bs,subset,plans,full)])
    assert np.isfinite(z).all()and z.ndim==1
    return z
def approved(attempts):
    return {u:{k:tuple(tuple(e)for e in r[-1][k])for k in ('nodes','links')}
       for u,r in attempts.items() if r and r[-1]['passed']}
class PassBit:
    """Only this object reads rewards while learning. No dev answers are needed."""
    def __init__(self,area,bs):
        self.__reference=references(area,'stream',bs)
        self.__visited=set()
    def batch(self,group,values):
        assert not self.__visited.intersection(group)
        self.__visited.update(group)
        logs={}
        for u,b in group.items():
            assert all(np.isfinite(values[u][e])for e in required(b))
            rec=collect(b,values[u],verify_only(self.__reference[u]))
            assert len(rec)<=8 and all(t['passed']==0 for t in rec[:-1])
            assert len(rec)==len(set(str((r['nodes'],r['links']))for r in rec))
            logs[u]=rec
        return logs
def markers(logs):
    return dict(n=len(logs),passed=len(approved(logs)),empty=sum(not r for r in logs.values()),
          first=sum(r[0]['passed']for r in logs.values()if r),cost=sum(len(r)for r in logs.values()))
def logapproved(plans):
    return {u:dict(nodes=tx(v['nodes']),links=tx(v['links']),passed=1)for u,v in plans.items()}
def sizes():
    for alpha in AREACODES:
        area=AREACODES[alpha]
        stream=boards(area,'stream');dev=boards(area,'dev')
        f=blocks(stream)
        v=original('olmo1',alpha,stream)
        reward=PassBit(area,stream)
        bank={};count=0
        for level,group in enumerate(f):
            scores0=start(area,group,v)
            current=unpack(stream,group,pack(stream,group,scores0))
            log=reward.batch(group,current)
            assert log==PassBit(area,group).batch(group,scores0)
            bank.update(approved(log))
            p=pack(stream,bank,v,bank)
            safe=unpack(stream,bank,p,bank)
            assert np.array_equal(p,pack(stream,bank,safe,bank))
            total=sum(len(required(b,full=level==0))for b in group.values())
            count+=total+len(p)
            print(alpha,level,markers(log),len(bank),total,len(p),flush=True)
        ndev=sum(len(required(b))for b in dev.values())
        print(alpha,'query-only dev',ndev,'calls',count+ndev,'excluding cache',count+ndev-sum(len(required(b,full=True))for b in f[0].values()))
if __name__=='__main__':sizes()

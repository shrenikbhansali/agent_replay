"""One query per earlier request. Keep unused outcomes outside the history document."""
import agent_signals
from drafts import public,HOME,ROOT,hashed,SRC
from world465 import write,read,sha
from refresh import normalize,tasks,TASKS
from pathlib import Path
from collections import defaultdict,Counter
import os,sys,json
OUT=ROOT/'results/program/480'
HIST=OUT/'history.json'
SPLIT=OUT/'groups.json'
def files():
    return [Path(__file__),HOME/'manifest.json',TASKS,ROOT/'notes'/'480_pre.md']+[
        ROOT/'src'/(n+'.py') for n in ('moresamples','refresh','drafts','queryoracle','draftexec','schoolscore','exercisecheck','sql_guard','board466')]
def pins():return {p.name:sha(p)for p in files()}
def split(v):
    w=v['work'];by=defaultdict(lambda:defaultdict(list))
    for u in v['dev']:
        key=' '.join(sorted(normalize(w[u]['q']).split()))
        by[w[u]['db']][key].append(u)
    def both(b):
        a=by[b];kk=sorted(a,key=lambda k:hashed('480|'+b+'|'+k))
        return {name:[u for k in part for u in a[k]] for name,part in [('early',kk[:len(kk)//2]),('future',kk[len(kk)//2:])]}
    groups={b:both(b)for b in sorted(by)}
    assert Counter(i for z in groups.values()for k in z.values()for i in k)==Counter(v['dev'])and len(by)==28
    return groups
def load():
    x=read(HIST);v=public();g=split(v)
    assert x['sources']==pins()and x['split']==sha(SPLIT)and g==read(SPLIT)
    assert all(u in g[v['work'][u]['db']]['early']for u in x['approved'])
    return v,g,x
def collect():
    from board466 import tok
    from moresamples import prior
    from exercisecheck import records
    from schoolscore import execute
    from queryoracle import lookup,checks
    v=public();g=split(v);s=write(SPLIT,g)
    ids=[u for z in g.values()for u in z['early']]
    print('locked',s,len(ids),len(v['dev'])-len(ids),flush=True)
    d,r=prior('7','D',3731);p=d/'M.jsonl';a=r['routes']['M']
    assert a['output']==sha(p)
    y=records(tok('olmo7'),p,tasks('M'),a['cost'])
    actions={u:y[u]['sql'] for u in ids}
    reg,n=execute(dict(v,dev=ids),dict(greedy=actions))
    assert set(reg)==set(actions)
    truth,_=lookup('7',4)
    def ok(u):
        t=truth[u];fp=reg[u]['greedy'][1]
        return bool(t and fp and fp[t[0]]==t[1])
    approved={u:actions[u]for u in ids if ok(u)}
    costs=dict(prompts=len(ids),input=sum(y[u]['inp']for u in ids),output=sum(y[u]['out']for u in ids),unique_executed=n,
               verdicts=len(ids),approvals=len(approved))
    print('history',costs,flush=True)
    print('receipt',write(HIST,dict(split=s,sources=pins(),seed=3731,adapter=r['adapter'],greedy=sha(p),
        oracle_files=checks('7',4),approved=approved,costs=costs)))
if __name__=='__main__':
    os.umask(0o077);collect()

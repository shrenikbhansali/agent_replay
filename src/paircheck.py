"""379. Check the approvals, pairing rule, traces and generation records independently before use."""
from panelverify import tokenizer,check,auditfiles,store,audit
from pairlearn import ROOT,OUT,path,sha,read,write,SEED,COND,ROUTES,tasks,TASKS,trials,name,args,files,DATA,planned
from pairbank import build
from refreshlm import complete
import sys,numpy as np
def stem(s):return f'verified379_{s}'
def manifest(s):return OUT/(stem(s)+'.json')
def deps(s):return files(s)+auditfiles()+[DATA,TASKS,path(s),ROOT/'src'/'paircheck.py']
def verified(s):
    z=audit(OUT,stem(s))
    assert z['files']=={p.name:sha(p)for p in deps(s)}
    return z
def run(s):
    tok=tokenizer(s);body={};cost={}
    b=planned(s);assert b==build(s,tok)
    base,fit=complete(s,'adapt','fit')
    rec=read(base/'train.json')
    schedule=np.array(rec['steps']).reshape(-1)
    req={g:tasks(g)for g in ROUTES}
    for v in COND:
        z,c,r=check(tok,s,name(s,v),args(s,v),files(s),trials(s,v),req)
        assert r['corpus']==sha(DATA)and r['plan']==sha(path(s))and r['requests']==sha(TASKS)
        hist=read(ROOT/'runs'/c['job']/'train.json')
        assert hist['steps']==rec['steps']
        assert [a['output']for a in hist['stats']]==[a['output']for a in rec['stats']]
        chosen=set(b['routes'][v])
        c['contexts']=sum(b['ids'][i]in chosen for i in schedule)
        cost[v]=c
        for g,t in z.items():body[v+'.'+g]=t
    assert len({v['output']for v in cost.values()})==1
    store(OUT,stem(s),deps(s),body,cost,dict(size=s,seed=SEED))
if __name__=='__main__':run(*sys.argv[1:])

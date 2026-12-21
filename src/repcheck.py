"""373. Verify a crossed seed at one size, with no reading of new grades."""
from panelverify import tokenizer,check,auditfiles,store,audit
from rep373 import ROOT,OUT,DATA,TASKS,SEEDS,VARS,WAYS,args,name,files,records,tasks,sha,read
from contextbank import create
import sys
def stem(s,k):return f'verified_{s}_{k}'
def manifest(s,k):return OUT/(stem(s,k)+'.json')
def deps(s):return files(s)+auditfiles()+[DATA,TASKS,ROOT/'src'/'repcheck.py']
def verified(s,k):
    z=audit(OUT,stem(s,k))
    assert z['files']=={p.name:sha(p)for p in deps(s)}
    return z
def run(s,k):
    tok=tokenizer(s);body={};cost={}
    assert create()==read(DATA)
    req={g:tasks(g)for g in WAYS}
    for v in VARS:
        z,c,r=check(tok,s,name(s,v,k),args(s,v,k),files(s),records(v),req)
        assert r['corpus']==sha(DATA)and r['requests']==sha(TASKS)
        cost[v]=c
        for g,t in z.items():body[v+'.'+g]=t
    assert len({v['output']for v in cost.values()})==1
    store(OUT,stem(s,k),deps(s),body,cost,dict(size=s,seed=k))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))

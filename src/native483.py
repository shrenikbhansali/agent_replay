"""Use a local archive of successful SQL actions on natural requests without any schema change."""
import trial483 as base
from trial483 import ROOT,sha,write,read,Path,params,tok,os,sys
from history480 import load as earlier,HIST,SPLIT
from drafts import hashed
from refresh import text,get,TASKS
from collections import Counter
import math
TAG='483'
OUT=ROOT/'results/program'/TAG
DOC=OUT/'requests.json'
POLICIES='NPHTRJ'
def files():
    return base.files()+[Path(__file__),HIST,SPLIT,TASKS,ROOT/'notes/483_pre.md',ROOT/'src/history480.py',ROOT/'src/refresh.py']
def load():
    z=read(DOC);assert z['files']=={p.name:sha(p)for p in files()}
    return z
def sim(x,y):
    a,b=text(x),text(y)
    return len(a&b)/math.sqrt(max(len(a)*len(b),1))
def make():
    from sql_write import pack
    v,g,x=earlier();w=v['work'];app=x['approved'];p=get(TASKS)['panel']
    pool={};req={}
    for db,z in g.items():
        prior=[u for u in z['early']if u in app]
        assert len(prior)>=2
        for u in z['future']:
            assert u not in prior
            q=w[u]['q'];near=sorted(prior,key=lambda j:(-sim(q,w[j]['q']),hashed('483N|'+u+'|'+j)))[:3]
            random=sorted(prior,key=lambda j:hashed('483R|'+u+'|'+j))[:3]
            n=p[u]['D']
            def local(ids,delta=0):
                return ('These are solved examples from this database.\n'+'\n'.join(
                    'Question: '+w[j]['q']+'\nSQL: '+app[ids[(a+delta)%len(ids)]]for a,j in enumerate(ids))+
                    '\n\nCurrent task:\n'+n)
            t=dict(N=n,P=p[u]['M'],H=local(near),T=local(near[:1]),R=local(random),J=local(near,1))
            keys={}
            for k,s in t.items():
                y=hashed('483|'+s);assert pool.setdefault(y,s)==s
                keys[k]=y
            req[u]=dict(db=db,near=near,random=random,sim=sim(q,w[near[0]]['q']),keys=keys)
    assert len(req)==626 and not set(req)&set(app)
    print('unique',len(pool),'corrupt identical',sum(x['keys']['H']==x['keys']['J']for x in req.values()),flush=True)
    for model in ('olmo7','zd'):
        g=pack(sorted(pool.items()),tok(model),3936)
        print(model,len(g),max(len(a)for k,a in g),sum(len(a)for k,a in g))
    code={p.name:sha(p)for p in files()}
    print('frozen',write(DOC,dict(files=code,prior=x['costs'],pool=pool,req=req)))
def paths():return files()+[DOC]
def output(m,stage):return base.location(OUT,m,stage)
def seal(m,stage,jobs):base.seal(TAG,DOC,load()['pool'],paths(),output(m,stage),m,stage,jobs)
def locked(m,stage):return base.verify(output(m,stage),paths())
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='prepare':make()
    elif sys.argv[1]=='seal':seal(*sys.argv[2:4],sys.argv[4:])
    else:base.run(TAG,DOC,sorted(load()['pool'].items()),paths(),params(*sys.argv[1:]))

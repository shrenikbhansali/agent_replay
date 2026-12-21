"""Student learning in household trials. No simulator or pending outcome input."""
from observe436 import ROOT,HERE,PUB,BOOT,VOC,SEED,Task,ti,li,T,L,ghash,sha,read,write,prior,bootstrap,exposures,summary,scripts,NS,np
from skill_search import vocab
from skill_nouns import prompt
import os,sys,random,json
BASE=HERE/'student454'
PLAN=ROOT/'notes'/'454_household_pre.md'
TRIALS=(4541,4542,4543)
SIZES=('1','7')
def release(k):return BASE/f'teacher{k}.json'
def pins():
    return {p.name:sha(p)for p in (PUB,BOOT,PLAN,ROOT/'src'/'draw454.py',ROOT/'src'/'house454.py')}
def config(s,k):
    assert s in SIZES and k in TRIALS
    return NS(size=s,agent='olmo'+s,batch=16,steps=96,lr=3.e-5,seed=k)
def name(s,k):return f'student454_{s}_{k}'
def files(k):
    return list(dict.fromkeys([*scripts(),PLAN,release(k),PUB,BOOT,VOC]+[ROOT/'src'/(p+'.py')
        for p in ('lmcore','skill_prior','skill_learn','house454','draw454','train454')]))
def data(k):
    q,ini=bootstrap()
    v=read(release(k))
    assert set(v)=={'wins','k','pins'} and v['k']==k and v['pins']==pins()
    add=v['wins'];assert set(add)<=set(q['trial'])and not set(add)&set(ini)
    assert [u for u in q['trial']if u in add]==list(add)
    for u,z in add.items():
        assert z['agent']=='dense'and z['status']['win']and z['status']['commands']==len(z['log'])<=10
    s=exposures(q,{**ini,**add})
    s.teacher=add;s.initial=len(ini)
    return q,s
def examples(a,b):
    txt=[prompt(t,l,k)for k in range(3)for t in vocab['target'].values()for l in vocab['location'].values()]
    g=[p for p in b.pairs if p[0]==b.log[p[3]].task.ix];assert g
    rng=random.Random(a.seed)
    sel=[];ids=[]
    for _ in range(a.batch*a.steps):
        h=rng.choice(g if rng.random()<.5 else b.pairs)
        t,x,y,*_=h;idx=rng.randrange(3)
        u=(idx*T+t)*L
        sel.extend((txt[u+x],txt[u+y]));ids.append([idx,*h])
    return txt,sel,ids
def check(k):
    q,b=data(k)
    t,z,ids=examples(config('7',k),b)
    print('data',k,len(q['trial']),len(b.teacher),summary(b),len(t),len(z),ghash(json.dumps(ids)),flush=True)
if __name__=='__main__':
    for k in TRIALS:check(k)

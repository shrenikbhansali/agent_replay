"""414. All inputs are public schemas, requests and approved solutions in the original prefix."""
from refresh import ROOT,TASKS,BANK,get,read,write,sha,keys,text,normalize,multiple,public
from rep373 import OUT
import numpy as np,random
HERE=OUT/'prompts414'
PLAN=HERE/'prompts.json'
NEW='PQJKTWUV'
def files():return [TASKS,BANK,ROOT/'notes'/'414_prompt_pre.md',ROOT/'src'/'prompts414.py',ROOT/'src'/'refresh.py']
def extend():
    b=get(BANK);arch=b['examples'];base=get(TASKS);w=public()['work']
    src=[u for u,q,y in arch];target=base['probe']+base['dev']
    q={u:w[u]['q']for u in src+target};db={u:w[u]['db']for u in q};norm={u:normalize(t)for u,t in q.items()}
    assert len(src)==len(set(src))==2271 and set(src).isdisjoint(target)and len(target)==2680==len(set(target))
    gram=np.round(keys(*[[text(q[u])for u in z]for z in (src,target)]),12)
    pair={u:[q[u],y]for u,p,y in arch}
    results={};demos={}
    for i,u in enumerate(target):
        p=base['panel'][u];d=demos[u]={};r=results[u]={}
        def verify(z):
            assert len({db[t]for t in [u]+z})==len(z)+1 and all(norm[t]!=norm[u]for t in z)
        def template(z):return multiple([pair[t]for t in z],p['D'])
        for g,(l,h,j,k)in [('M','PQJK'),('X','TWUV')]:
            old=base['demos'][g][u];verify(old)
            assert template(old)==p[g]and len(old)==3
            d[l]=old[1:]+old[:1];d[h]=old[2:]+old[:2]
            order=np.argsort(-gram[i],kind='stable')if g=='M'else random.Random('363|'+u).sample(range(len(src)),len(src))
            todo=list(old);skip={db[t]for t in [u]+old}
            for n in order:
                x=src[n]
                if db[x]in skip or norm[x]==norm[u]:continue
                skip.add(db[x]);todo.append(x)
                if len(todo)==9:break
            assert len(todo)==9
            verify(todo)
            d[j]=todo[3:6];d[k]=todo[6:9]
        for g in NEW:r[g]=template(d[g])
    return dict(inputs={p.name:sha(p)for p in files()},ids=target,panel=results,demos=demos)
def cached():
    t=read(PLAN)
    assert t['inputs']=={p.name:sha(p)for p in files()}
    return t
def items(t,g):
    src=t if g in NEW else get(TASKS)
    return [[u,src['panel'][u][g]]for u in t['ids']]
def run():
    from panelverify import tokenizer
    from sql_write import pack
    HERE.mkdir(exist_ok=True)
    assert not PLAN.exists()
    z=extend()
    tok=tokenizer('7')
    ns={}
    for g in 'MX'+NEW:
        rows=pack(items(z,g),tok,4096-160)
        ns[g]=dict((u,len(x))for u,x in rows);assert len(ns[g])==2680
        l=list(ns[g].values());print('prompt',g,len(l),sum(l),max(l),flush=True)
    for a,b in [('M','P'),('M','Q'),('X','T'),('X','W')]:
        diff=[ns[a][u]-ns[b][u]for u in z['ids']]
        print('length shifts',a,b,min(diff),max(diff),sum(t!=0 for t in diff))
    print('frozen',write(PLAN,z))
if __name__=='__main__':run()

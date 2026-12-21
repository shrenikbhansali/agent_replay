"""Build local conventions from verified demonstrations in foreign domains."""
import agent_signals
from world465 import ROOT,EVAL,SUPPORT,WORLDS,world,answer,make_db,base,index,h,sha,read,write,PUB
from board466 import tok
from language465 import instruction
from sql465 import statement
from draftexec import stored_objects,bounded,run_sql
from refresh import multiple
from moresamples import prior,SEEDS
from dataclasses import replace
from pathlib import Path
import os,itertools,numpy as np
OUT=ROOT/'results/program/469';DOC=OUT/'inputs.json'
def files():
    return [PUB,ROOT/'notes/469_pre.md']+[ROOT/'src'/(n+'.py')for n in ('board469','world465','oracle465','sql465','language465','refresh','drafts','board466','moresamples')]
def load():
    z=read(DOC)
    assert z['files']=={p.name:sha(p)for p in files()}
    return z
def opaque(d):return f'List the IDs of {d.a} that qualify for the Harbor report. Return each ID just once.'
def sources(d):return [replace(SUPPORT[k],T=d.T,day=d.day,tag=d.tag,mark=d.mark)for k in (0,1,7)]
def support(d):
    verified={}
    for s in sources(d):
        assert s.entity not in {q.entity for q in EVAL}
        qi={(i,r):statement(s,i,r)for i,r in itertools.product(range(30),range(2))}
        for w in range(WORLDS):
            rows=world(s,w);c=bounded(make_db(s,rows))
            for (i,r),q in qi.items():
                ok,tables,x=run_sql(c,q)
                assert ok=='ok'and sorted(x)==[(k,)for k in answer(s,i,r,rows)]
            c.close();stored_objects.cache_clear()
        for (i,r),q in qi.items():verified[s.entity,i,r]=q
    return verified
def conditions(d,i,bank):
    Q=base(d,opaque(d));z={}
    for r in (0,1):
        short=[];long=[]
        for s in sources(d):
            q=bank[s.entity,i,r]
            short.append((opaque(s),q))
            long.append((opaque(s)+' Report rule: '+instruction(s,i,r,1),q))
        z['U'+str(r)]=multiple(short,Q)
        z['L'+str(r)]=multiple(long,Q)
        for t in range(2):
            name='E'+str(t)+str(r)
            z[name]=multiple(short,base(d,instruction(d,i,t,0)))
    assert len(set(z.values()))==8
    split=lambda a:a.split('\n\nCurrent task:\n')
    assert len({split(s)[1]for k,s in z.items()if k[0]!='E'})==1
    for t in ('0','1'):
        assert split(z['E'+t+'0'])[1]==split(z['E'+t+'1'])[1]
        assert split(z['E0'+t])[0]==split(z['E1'+t])[0]==split(z['U'+t])[0]
    return z
def run():
    from sql_write import pack
    os.umask(0o077)
    rows={};allkeys=set()
    for d in EVAL:
        b=support(d)
        for i in range(30):
            f=index(d,i)
            z=conditions(d,i,b)
            for key,t in z.items():
                u=h('469|'+f+'|'+key)
                rows[u]=dict(db=d.entity,prompt=t)
                allkeys.add(t)
        print(d.entity,'validated',len(b),len(rows),flush=True)
    # If multiple logical predicates have identical surface form, do not collapse graded requests.
    print('text identities',len(set(allkeys)),len(rows))
    ids=sorted(rows,key=lambda s:h('order|'+s))
    for m in ('olmo7','olmo1','zd'):
        tr=tok(m)
        vals=pack([(u,rows[u]['prompt'])for u in ids],tr,3936)
        z=np.array([len(x)for u,x in vals])
        print(m,len(vals),z.min(),z.mean(),z.max(),flush=True)
    for v,k in itertools.product('DMX',SEEDS):prior('7',v,k)
    assert len(rows)==960
    print('frozen',write(DOC,dict(rows=rows,ids=ids,files={p.name:sha(p)for p in files()})))
if __name__=='__main__':run()

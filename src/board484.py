"""Present the same two words as declarations or as an executable interface."""
import trial483 as base
from trial483 import ROOT,sha,write,read,Path,params,tok,os,sys
from alias484 import audit,schema,glossary
from drafts import hashed,asks
from board482 import DOC as DATA,load as original
from collections import Counter
TAG='484';OUT=ROOT/'results/program'/TAG;DOC=OUT/'interface.json'
def files():
    return base.files()+[Path(__file__),DATA,ROOT/'notes/484_pre.md']+[ROOT/'src'/(f+'.py')for f in
                      ('drafts','board482','alias484','catalog480')]
def paths():return files()+[DOC]
def load():
    z=read(DOC);assert z['sources']=={p.name:sha(p)for p in files()}
    return z
def make():
    from sql_write import pack
    z=original()
    # Only visible schemas and H histories enter the compiler. No field options, training programs, or later requests.
    mappings={};nt=Counter();sid=Counter()
    for db,row in z['source'].items():
        vis=row['vis'];examples=row['examples']
        xx=[audit(vis,raw)for raw in examples]
        for k,v in xx[0][1].items():nt[len(v['words'])]+=1;sid['collisions']+=int(v['collision'])
        lab=[r[0]for r in xx];assert lab[0]!=lab[1] and schema(vis,lab[0])==schema(vis,lab[1])
        mappings[db]=dict(maps=lab,detail=[r[1]for r in xx],interface=schema(vis,lab[0]))
    # Only after compilation recover the question from the unmodified N prompt.
    from history480 import load as group
    _,g,_=group()
    items={};pool={}
    for db,node in mappings.items():
        for u in g[db]['future']:
            n=z['pool'][z['index'][u]['N']]
            assert n.endswith('\nSQL:')
            q=n[:-5].rsplit('\nQuestion: ',1)[-1]
            assert n==list(asks(q,**z['source'][db]['vis']))[1]
            a=list(asks(q,**node['interface']))[1]
            calls=dict(A=a)
            for j,m in enumerate(node['maps']):
                prefix=glossary(m)
                calls['G'+str(j)]=prefix+n
                calls['R'+str(j)]=prefix+a
            assert len(set(calls.values()))==5
            keys={}
            for k,t in calls.items():
                h=hashed('484|'+t);assert pool.setdefault(h,t)==t
                keys[k]=h
            items[u]=dict(db=db,requests=keys)
    assert set(items)==set(z['index'])and len(pool)==5*577
    print('compiler lengths',nt,'collisions',sid)
    for model in ('olmo7','zd'):
        p=pack(sorted(pool.items()),tok(model),3936)
        print(model,len(p),max(len(a)for _,a in p),sum(len(a)for _,a in p))
    print('frozen',write(DOC,dict(sources={p.name:sha(p)for p in files()},mappings=mappings,pool=pool,items=items)))
def output(m,stage):return base.location(OUT,m,stage)
def seal(m,stage,jobs):base.seal(TAG,DOC,load()['pool'],paths(),output(m,stage),m,stage,jobs)
def locked(m,stage):return base.verify(output(m,stage),paths())
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='prepare':make()
    elif sys.argv[1]=='seal':seal(*sys.argv[2:4],sys.argv[4:])
    else:base.run(TAG,DOC,sorted(load()['pool'].items()),paths(),params(*sys.argv[1:]))

"""398. The prefix of approved programs is a source of synthetic supervision. No new language model calls."""
from edits396 import ROOT,OUT,index,options,BASE,parse,render,transform,library,read,write,sha,NS,normalize
from edits396 import like,question,execute,verified_archive
from mine395 import rows
import sys,collections,math,time
BOOK=OUT/'lessons398.json'
def inputs():
    return {p.name:sha(p)for p in [OUT/'bank.json',ROOT/'notes'/'398_replay_pre.md',
        *[ROOT/'src'/(key+'.py')for key in ('lessons398','treeops','mine395','edits396','querybasis','schoolscore','sql_guard')]]}
def ready():
    b=read(BOOK);assert b['inputs']==inputs()
    return b
def transform_true(a,u,q,ref):
    x=parse(q)
    if x is None:return []
    v=a.w['work'];attr=question(v[u]['q']);db=v[u]['db']
    sim={t:like(attr,w)for t,w in ref.items()if v[t]['db']!=db and w.clean!=attr.clean}
    opts={};src=render(x)
    for j,r in enumerate(a.bank):
        z=transform(x,r['op'])
        if not z or z==q or z==src:continue
        other=[t for t in r['uids']if t in sim]
        if not other:continue
        scores=sorted([sim[t]for t in other],reverse=True)
        n=len(set(v[t]['db']for t in other))
        value=scores[0]+.18*sum(scores[:3])/min(3,len(scores))+.065*math.log1p(n)
        opts[z]=max(opts.get(z,(-1,0)),(round(value,9),-j))
    return sorted(opts,key=lambda t:(-opts[t][0],-opts[t][1],t))[:6]
def run():
    assert not BOOK.exists()
    v,x,obs=verified_archive('7',4)
    a=NS(w=v,bank=library()['rules']);idx=index(a)
    old=rows('7',4,('main',))['B']
    ids=[];q={k:{}for k in range(10)}
    act={};t=time.monotonic()
    for u,j,y in zip(v['stream'][:4311],old['stream'],old['bits']):
        if not y:continue
        ids.append(u);act[u]=j;assert j>=0
        for i,g in enumerate(v['work'][u]['actions']):q[i][u]=x[g]['sql']
        edits=transform_true(a,u,q[j][u],idx)
        for i in range(6):q[i+4][u]=edits[i]if i<len(edits)else None
        if len(ids)%500==0:print('created',len(ids),round(time.monotonic()-t,1),flush=True)
    assert len(ids)==2271
    z,calls=execute(dict(v,dev=ids),q)
    new=0;book={};counts=collections.Counter()
    for u in ids:
        j=act[u];target=z[u][j][1];assert target
        assert all(list(z[u][i][0])==obs[u]['meta'][i]for i in range(4))
        orig={q[i][u]for i in range(4)}
        new+=len({q[i][u]for i in range(4,10)if q[i][u]and q[i][u]not in orig})
        def doc(i):return [q[i][u],z[u][i][0]]
        record=dict(approved=doc(j),actual=[],synthetic=[])
        for key,group in [('actual',range(4)),('synthetic',range(4,10))]:
            seen=set()
            for i in group:
                b=z[u][i][1]
                if b and b[1]!=target[1]and q[i][u]not in seen:
                    record[key].append(doc(i));seen.add(q[i][u])
            counts[key]+=len(record[key])
            counts[key+'_questions']+=bool(record[key])
        book[u]=record
    print('verified',counts,calls,new,write(BOOK,dict(inputs=inputs(),book=book,calls=calls,additional=new)))
if __name__=='__main__':run()

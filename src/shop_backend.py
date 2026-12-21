"""306. Bounded search episode and terminal-only feedback. The private table stays in its own process."""
import sys,time,os,json
from pathlib import Path
from shop_world import HOME,OUT,read,sha,ROOT
from shop_queries import filename,METHODS,FOLDER
PRIVATE=HOME/'engine306'
def piece(k):
    return PRIVATE/f'train_{k}.json'
def pages(split):
    assert split in ('train','dev')
    a=read(filename(split,'metadata'))
    assert sha(filename(split,'tasks'))==a['tasks'] and sha(filename(split,'items'))==a['items']
    tasks=read(filename(split,'tasks'));goods=read(filename(split,'items'))
    assert len(tasks)==a['counts']['tasks'] and len(goods)==a['counts']['items']
    return tasks,goods

def apply(request,goods,trace,complete=True):
    """Execute submitted actions against the closed, filtered simulation."""
    # Exact spelling required for an action, including a search.
    assert trace and trace[0][0]=='search' and len(trace[0])==3
    mode,q=trace[0][1:]
    assert request['forms'][mode]==q
    options=request['results'][mode]
    if not options:
        assert len(trace)==1
        return None,{}
    assert len(trace)>=3 and trace[1][0]=='open' and len(trace[1])==2
    k=trace[1][1]
    assert k in options
    doc=goods[k]
    selected={}
    for a,g,v in trace[2:-1]:
        assert a=='select' and g in doc['options'] and v in doc['options'][g] and g not in selected
        selected[g]=v
    assert trace[-1]==['commit']
    if complete:assert set(selected)=={g for g,w in doc['options'].items() if w}
    return k,selected
def finish(entry,options):
    ty,hits,denom,cards=entry
    used=0
    for v in options.values():used|=cards.get(v,0)
    return ((hits+used.bit_count())/denom)*ty
def boot():
    tasks,goods=pages('train')
    secret={}
    for j in range(4):
        p=piece(j);status=read(p.with_suffix('.status'))
        assert status['digest']==sha(p) and status['source']==sha(ROOT/'src'/'shop_tables.py')
        assert status['backend']==sha(Path(__file__))and status['search']==sha(filename('train','metadata'))
        z=read(p)
        assert secret.keys().isdisjoint(z)
        secret.update(z)
    assert set(secret)==set(tasks)
    return tasks,goods,secret
def rpc():
    tasks,goods,secret=boot();n=0
    print('ok',flush=True)
    for line in sys.stdin:
        data=json.loads(line)
        if data is None:break
        results=[]
        for u,actions in data:
            k,options=apply(tasks[u],goods,actions)
            results.append(0. if k is None else finish(secret[u][k],options))
        n+=len(data)
        print(json.dumps(results,separators=(',',':')),flush=True)
    print(n,flush=True)
if __name__=='__main__':rpc()

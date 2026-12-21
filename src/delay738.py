"""Install two demonstrations per API before any gradient updates on that release."""
import sqlite3,sys,os,math,json,itertools,collections,functools
from types import SimpleNamespace as NS
import curr727 as design
from curr727 import ROOT,Path,old,load,put,sha,hx,t,gen,panel,tokenize
from prompt710 import normal,call
OUT=ROOT/'results/program/738'
DOC=ROOT/'notes/738_pre.md'
VIEWS=('D','F','R','L')
CELLS=VIEWS+('B','Q','E','H')+design.PAIRED
def config(m,o,v):
    assert v in CELLS and m in t.NAMES and o=='0'
    return NS(m=m,order=o,policy=v,seed=old.SEED,batch=16,passes=2,lr=.0001,rank=8,cap=160)
def loc(m):return OUT/(m+'.json')
def pins(m):
    p=design.pins(m)
    for path in [DOC,Path(__file__),design.loc(m)]:
        if path==design.loc(m)and m not in ('olmo7','olmo1'):continue
        p['files'][str(path.resolve().relative_to(ROOT))]=sha(path)
    return p
@functools.lru_cache(None)
def memory(i):
    x=design.memory(i)
    assert len(x)==len({r['key']for r in x})==2*len(old.state(i)[0])
    assert set(collections.Counter(r['action']for r in x).values())=={2}
    assert all(r['at']<=i for r in x)
    return x
@functools.lru_cache(24576)
def rank(i,q):
    near=old.split.rank({'q':q},[x for x in memory(i)if normal(x['q'])!=normal(q)])[:2]
    assert len(near)==2 and all(normal(x['q'])!=normal(q)for x in near)
    return near
def message(i,q,v):
    assert v in VIEWS
    return old.message(q,old.state(i)[0]if v in ('F','L')else [],rank(i,q)if v in ('R','L')else [])
def code(k,v):return k+'.'+v
def cache(tr,i):
    q=old.state(i)[2]+(memory(i-1)if i else [])
    idx={x['key']:x for x in q}
    assert len(idx)==len(q)
    work=[(code(k,v),message(i,x['q'],v),call(x))for k,x in sorted(idx.items())for v in VIEWS]
    data={x[0]:x for x in tokenize(tr,work)}
    assert len(data)==len(work)
    for k in idx:
        assert len({tuple(data[code(k,v)][2])for v in VIEWS})==1
        assert 0<len(data[code(k,'D')][2])<=160
        assert max(len(data[code(k,v)][1])+len(data[code(k,v)][2])for v in VIEWS)<3950
    return idx,data
def practice(a,i,base):
    idx,data=base
    v=a.policy
    schedule=design.dispatch(i,v if v in ('B','Q','E')+design.PAIRED else 'B')
    def choose(k,b):
        if v in VIEWS:return v
        if v=='H':return 'R'if rank(i,idx[k]['q'])[0]['at']==i else 'D'
        return 'R'if b else 'D'
    raw=[[(k,choose(k,b))for k,b in g]for g in schedule]
    tags=[[k for k,b in g]for g in raw]
    groups=[[code(k,b)for k,b in g]for g in raw]
    chosen={key:data[key]for key in sorted(set(itertools.chain.from_iterable(groups)))}
    targets=[[data[k][2]for k in g]for g in groups]
    costs=collections.Counter()
    for g in groups:costs.update(t.batchcost([chosen[k]for k in g]))
    fresh=[p for g in raw for k,p in g if idx[k]['at']==i]
    oldviews=[p for g in raw for k,p in g if idx[k]['at']<i]
    assert costs['n']==len(groups)*a.batch==len(fresh)+len(oldviews)
    if v in design.PAIRED+('B',):
        assert all(sum(p=='R'for k,p in g)==8 for g in raw)
        assert len(fresh)==2*fresh.count('R') and len(oldviews)==2*oldviews.count('R')
    if v in ('D','F','B','Q','E')+design.PAIRED and a.m in ('olmo7','olmo1'):
        before=load(design.loc(a.m))['bills'][{'D':'Z'}.get(v,v)][i]
        assert hx(tags)==before['order']and hx(targets)==before['labels']and costs['out']==before['outputs']
        if v in ('D','F'):assert costs['inp']==before['inputs']and costs['padded']==before['padded']
    bill=dict(stage=i,policy=v,steps=len(groups),new=len(fresh),old=len(oldviews),capacity=len(memory(i)),
        inventory=len(old.state(i)[0]),n=costs['n'],inputs=costs['inp'],outputs=costs['out'],padded=costs['padded'],
        history=hx(memory(i)),order=hx(tags),labels=hx(targets),tensors=hx(chosen),schedule=hx(groups),
        distinct=len(set(k for row in tags for k in row)),**{p+'new':fresh.count(p)for p in VIEWS},
        **{p+'old':oldviews.count(p)for p in VIEWS})
    return chosen,groups,bill
@functools.lru_cache(None)
def queries(i):
    j=min(i+1,3)
    # The API, label, originating release and split of each probe are withheld from the renderer.
    seen=memory(j)
    items=[{'q':x['q'],'key':x['key']}for x in seen]
    probe=sum([old.get('public',z)for z in range(j+1)],[])
    assert not {x['key']for x in probe}&{x['key']for x in old.state(j)[1]}
    assert not {normal(x['q'])for x in probe}&{normal(x['q'])for x in old.state(j)[1]}
    allq=sorted(items+probe,key=lambda q:hx(['blind',q['key']]))
    assert len({z['key']for z in allq})==len(allq)==18*len(old.state(j)[0])
    return allq
def questions(a,i):
    j=min(i+1,3)
    msgs={};routes={}
    for x in queries(i):
        assert set(x)=={'key','q'}
        routes[x['key']]={}
        for v in VIEWS:
            s=message(j,x['q'],v);h=hx(s)
            assert msgs.setdefault(h,s)==s
            routes[x['key']][v]=h
    assert len(msgs)==4*len(routes)
    return msgs,routes
def run(m):
    p=pins(m)
    tr=panel.FixedSize(t.tokenizer(m))
    stats=collections.defaultdict(list);reads=[]
    for i in range(4):
        base=cache(tr,i);common=None
        for v in CELLS:
            a=config(m,'0',v)
            _,__,bill=practice(a,i,base)
            stats[v].append(bill)
            value={k:bill[k]for k in ('history','order','labels','outputs','new','old','steps','n','distinct')}
            if common is None:common=value
            assert common==value
        msgs,routes=questions(a,i)
        size=[len(gen.prepare(tr,x))for x in msgs.values()]
        assert max(size)+a.cap<=3950
        reads.append(dict(data=hx(msgs),index=hx(routes),n=len(routes),distinct=len(msgs),inputs=sum(size),maxin=max(size)))
        print(m,i,reads[-1],flush=True)
    assert sum(x['n']for x in reads)==2916
    assert all(sum(x['steps']for x in budgets)==264 for budgets in stats.values())
    tr.check()
    assert p==pins(m)
    print('verified',put(loc(m),dict(job=os.environ['SLURM_JOB_ID'],sig=p,bills=stats,reads=reads)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

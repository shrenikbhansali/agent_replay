"""Textual invocation under four releases of STE training records. No observations or service execution."""
import sqlite3,sys,os,time,collections,functools,math
import batch709 as split
from batch709 import normal,call
from inspect708 import dump,payload
import practice535 as t
import generate526 as gen
import panel558 as panel
from record531 import ROOT,Path,sha,hx,put,load
from schoollm import tokenize
from types import SimpleNamespace as NS
OUT=ROOT/'results/program/710'
DOC=ROOT/'notes/710_pre.md'
CELLS=('A','M','N','S','P','T','L','AE','ME','NE')
SEED=16710
def config(m,o,v):
    assert m in t.NAMES and o=='0' and v in CELLS
    return NS(m=m,order=o,policy=v,style=v[0],equal=v.endswith('E'),seed=SEED,batch=16,passes=2,rank=8,lr=.0001,cap=160)
def pins(m):
    assert split.load(split.LOCK)['pins']==split.pins()
    paths=[DOC,split.DOC,split.LOCK,Path(__file__),Path(split.__file__),Path(split.src.__file__),Path(panel.__file__),
          Path(t.__file__),ROOT/'env'/(m+'.json'),*gen.basefiles(),
          *[ROOT/'src'/(q+'.py')for q in ('train500','seal511','schoollm','trace499','inspect708','replay707','catalogue699')]]
    return dict(files={str(k.resolve().relative_to(ROOT)):sha(k)for k in paths})
@functools.lru_cache(None)
def get(s,i):
    assert s in ('menu','fit','public','retain')
    return split.fetch(s,i)
@functools.lru_cache(None)
def state(i):
    assert 0<=i<4
    items=[dict(x,at=i)for x in get('fit',i)]
    roster=get('menu',i)
    assert set(roster)=={x['action']for x in items}
    byid={x['key']:x for x in items}
    active=[byid[k]for k in get('retain',i)]
    if i:
        prev,old,_,past=state(i-1)
        assert set(prev).isdisjoint(roster)
    else:prev=old=past=[]
    return sorted(roster+prev),old+items,items,past+active
def epoch(items,*salt):
    return sorted(items,key=lambda x:hx([SEED,*salt,x['key']]))
def choose(a,i):
    _,_,new,_=state(i)
    if i==0 or a.style=='S':return new
    pool=state(i-1)[3]
    if a.equal:
        use=[x for n in range(math.ceil(len(new)/len(pool)))for x in epoch(pool,'extra',i,n)][:len(new)]
    elif a.style=='P':use=epoch(new,'fill',i)[:len(pool)]
    else:use=pool
    return new+use
def message(q,roster,memory):
    prefix=('Choose one API to answer the request. Reply with the exact API name followed by one space and a JSON object '
        'containing the input arguments. Use {} if there are no arguments. Preserve capitalization and value types. '
        'Do not give an explanation or output the result.')
    if roster:prefix+='\nAvailable APIs, one per line:\n'+'\n'.join(roster)
    for demo in memory:prefix+='\nPrevious request: '+demo['q']+'\nCall: '+call(demo)
    return prefix+'\nRequest: '+q+'\nCall:'
def render(a,i,item,train):
    if not train:assert set(item)=={'q','key'}
    version=item['at']if train and a.style in ('A','T')else i
    roster,_,__,memory=state(version)
    assert 0<=version<=i
    if a.style=='N':roster=[]
    near=[]
    if a.style in ('T','L'):
        near=split.rank(item,[r for r in memory if normal(item['q'])!=normal(r['q'])])[:2]
        assert len(near)==2 and all(r['key']!=item['key']and r['at']<=version for r in near)
    return message(item['q'],roster,near),dict(roster=hx(roster),age=version,demos=[x['key']for x in near])
def practice(tr,a,i):
    roster,all_seen,new,mem=state(i)
    sel=choose(a,i)
    view={};table={};layers=[]
    for x in sel:
        k=x['key']
        if k not in table:
            q,view[k]=render(a,i,x,True)
            table[k]=(k,q,call(x))
    data={}
    for item in tokenize(tr,list(table.values())):
        k,ask,tgt=item
        assert k not in data and len(ask)<3100 and len(tgt)<=a.cap
        data[k]=item
    for rep in range(a.passes):
        keys=[sel[j]['key']for j in sorted(range(len(sel)),key=lambda j:hx([SEED,'opt',i,rep,j]))]
        layers.extend(keys[n:n+a.batch] for n in range(0,len(keys),a.batch))
    fee=collections.Counter()
    for step in layers:fee.update(t.batchcost([data[k]for k in step]))
    assert fee['n']==a.passes*len(sel)
    old=[x for x in sel if x['at']<i]
    before=state(i-1)[3]if i else []
    assert {x['key']for x in old}<={x['key']for x in before}
    bill=dict(stage=i+1,policy=a.policy,admitted=len(new),seen=len(all_seen),slots=len(sel),old=len(old),distinct=len(table),
        names=len(roster),buffer_before=len(before),buffer=len(mem),capacity=hx(mem),
        old_distinct=len({x['key']for x in old}),old_names=len({x['action']for x in old}),
        steps=len(layers),schedule=hx(layers),targets=hx({k:r[2]for k,r in data.items()}),prompts=hx(table),tokens=hx(data),
        shown=hx(view),registry=hx(roster),inputs=fee['inp'],outputs=fee['out'],padded=fee['padded'],
        maxout=max(len(r[2])for r in data.values()),maxin=max(len(r[1])for r in data.values()))
    return data,layers,bill
def questions(a,i):
    msgs={};routes={}
    seen={x['key']for x in state(i)[1]}
    for j in range(i+1):
        for x in get('public',j):
            assert x['key']not in routes and x['key']not in seen
            ask,info=render(a,i,x,False);k=hx(ask)
            assert k not in msgs
            msgs[k]=ask;routes[x['key']]=dict(prompt=k,**info)
    assert len(routes)==16*len(state(i)[0])
    return msgs,routes
def proof(tr,a,i):
    _,__,bill=practice(tr,a,i);q,r=questions(a,i)
    w=[len(gen.prepare(tr,s))for s in q.values()]
    assert max(w)+a.cap<=3950
    return dict(train=bill,ask=dict(n=len(r),requests=hx(r),messages=hx(q),maxin=max(w)))
def audit(m):
    sig=pins(m);tr=panel.FixedSize(t.tokenizer(m));test={};pairs={};public={}
    for v in CELLS:
        a=config(m,'0',v)
        test[v]=[proof(tr,a,i)for i in range(4)]
        for i,item in enumerate(test[v]):
            z=item['train'];q=item['ask']
            check={k:z[k]for k in ('steps','schedule','targets','outputs','capacity','registry','slots','old')}
            if v not in ('S','P'):assert pairs.setdefault((i,a.equal),check)==check
            style={'N':'N','T':'L','L':'L'}.get(a.style,'M')
            assert public.setdefault((i,style),q)==q
        print('proof',v,max(b['train']['maxout']for b in test[v]),sum(b['train']['inputs']for b in test[v]),
              sum(b['train']['steps']for b in test[v]),max(b['ask']['maxin']for b in test[v]),flush=True)
    tr.check();assert pins(m)==sig
    print('verified',put(OUT/(m+'.json'),dict(data=test,pins=sig,job=os.environ['SLURM_JOB_ID'])))
if __name__=='__main__':os.umask(0o077);audit(*sys.argv[1:])

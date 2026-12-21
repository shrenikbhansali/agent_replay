"""Materialize previous/current/implicit signature rehearsal and identical payloads across practices."""
import sqlite3,sys,os,collections,itertools,functools,math,json,time,re
import split688 as split
import practice535 as t
import generate526 as gen
import panel558 as panel
from schoollm import tokenize
from types import SimpleNamespace as NS
from split688 import ROOT,Path,hx,put,sha,load,norm
OUT=ROOT/'results/program/689'
DOC=ROOT/'notes/689_pre.md'
LOCK=OUT/'verified.json'
CAP=128
LIMIT=96
SEED=10689
CELLS=('A','M','N','P','S','T','L','A2','M2','AF','MF')
def config(m,o,v):
    assert m in t.NAMES and o in ('1','2','3','4','5')and v in CELLS
    return NS(m=m,order=o,policy=v,style=v[0],sample=v[1:]or '1',passes=1 if v.endswith('2')else 2,seed=SEED,
              batch=8,rank=8,lr=.0001,cap=CAP)
def pins(m):
    assert load(split.LOCK)['pins']==split.pins()
    paths=[DOC,split.DOC,split.LOCK,Path(__file__),Path(split.__file__),Path(split.raw.__file__),Path(panel.__file__),
           Path(t.__file__),ROOT/'env'/(m+'.json'),*gen.basefiles(),
           *[ROOT/'src'/(q+'.py')for q in ('train500','seal511','schoollm','trace499')]]
    return dict(files={str(k.resolve().relative_to(ROOT)):sha(k)for k in paths})
@functools.lru_cache(None)
def seq(o):
    rows=load(split.LOCK)['services'][o]
    assert len(set(rows))==len(rows)==8
    return rows
@functools.lru_cache(None)
def released(s,kind):
    assert kind in ('fit','schema','public')
    return split.fetch(kind,s)
def declare(d):
    return d['name']+'('+', '.join(d['required']+[p+'?'for p in d['optional']])+')'
def canonical(x):
    return x['method']+' '+json.dumps(x['args'],ensure_ascii=False,sort_keys=True,separators=(',',':'))
def history(x):
    return '\n'.join(('Customer'if a=='USER'else 'Assistant')+': '+b for a,b in x['text'])
def hash_order(xs,*args):return sorted(xs,key=lambda x:hx([SEED,*args,x['key']]))
@functools.lru_cache(None)
def state(o,i):
    assert 0<=i<8
    services=seq(o)[:i+1]
    bank=sorted({declare(d)for s in services for d in released(s,'schema')})
    new=[dict(x,at=i)for x in released(services[-1],'fit')]
    old=state(o,i-1)[1]if i else []
    items=old+new
    assert all(x['method']in [z.split('(')[0]for z in bank]for x in items)
    assert len({x['key']for x in items})==len(items)
    mem=hash_order(items,'retain')[:LIMIT]
    return bank,items,new,mem
def lexical(s):
    return frozenset(re.findall(r'[a-z0-9]+',norm(s)))
@functools.lru_cache(8192)
def rep(s):return lexical(s)
def rank(item,mem):
    curr=history(item)
    words=rep(curr)
    def score(x):
        p=rep(history(x))
        return (-len(p&words)/math.sqrt(max(1,len(p)*len(words))),x['key'])
    near=sorted((x for x in mem if x['dialogue']!=item['dialogue']and norm(history(x))!=norm(curr)),key=score)[:2]
    assert len(near)==2
    return near
def message(item,bank,examples):
    prefix=('Predict the next API call for this customer dialogue. Use all relevant information already provided. '
      'Reply on one line with just the exact method name, a space and a JSON object mapping argument names to string values. '
      'Keep the original spelling of values. Do not explain the call.')
    if bank:prefix+='\nAvailable functions (? after an optional argument):\n'+'\n'.join(bank)
    for x in examples:prefix+='\nEarlier dialogue:\n'+history(x)+'\nCall: '+canonical(x)
    return prefix+'\nCurrent dialogue:\n'+history(item)+'\nCall:'
def render(a,i,item,train):
    # No query identity, target or admission index is included in the serialized instruction.
    if not train:assert set(item)=={'key','text','dialogue','turn','first'}
    at=item['at']if train and a.style in ('A','T')else i
    assert 0<=at<=i
    bank,_,_,mem=state(a.order,at)
    show=[]if a.style=='N'else bank
    near=rank(item,mem)if a.style in ('L','T')else []
    return message(item,show,near),dict(schema=hx(show),age=at,examples=[x['key']for x in near])
def choose(a,i):
    bank,all_seen,new,mem=state(a.order,i)
    if not i or a.style=='S':return new,0
    _,previous,_,pool=state(a.order,i-1)
    n=len(new)
    if a.sample=='2':
        prior=hash_order(previous,'twice',i)[:2*n]
    elif a.sample=='F':
        prior=sum([hash_order(state(a.order,k)[2],'fifty')[:50]for k in range(i)],[])
    else:
        prior=[x for draw in range(math.ceil(n/len(pool)))for x in hash_order(pool,'replay',i,draw)][:n]
    assert all(x['at']<i for x in prior)
    if a.style=='P':return hash_order(new,'extra',i)+new,0
    return prior+new,len(prior)
def practice(tr,a,i):
    bank,seen,arrivals,mem=state(a.order,i)
    sel,old=choose(a,i)
    table={};shown={};plan=[]
    for x in sel:
        k=x['key']
        if k not in table:
            msg,shown[k]=render(a,i,x,True)
            table[k]=(k,msg,canonical(x))
    text={}
    for r in tokenize(tr,list(table.values())):
        k,q,ans=r;assert k not in text and 0<len(q)<=3400 and 0<len(ans)<=CAP
        text[k]=r
    for epoch in range(a.passes):
        keys=[sel[j]['key']for j in sorted(range(len(sel)),key=lambda j:hx([SEED,'schedule',epoch,i,j]))]
        plan.extend([keys[t0:t0+a.batch]for t0 in range(0,len(keys),a.batch)])
    fee=collections.Counter()
    for group in plan:fee.update(t.batchcost([text[k]for k in group]))
    assert fee['n']==len(sel)*a.passes
    records=dict(stage=i+1,policy=a.policy,admitted=len(arrivals),seen=len(seen),slots=len(sel),old=old,distinct=len(table),
         declarations=len(bank),buffer=len(mem),steps=len(plan),schedule=hx(plan),targets=hx({k:r[2]for k,r in text.items()}),
         prompts=hx(table),tokens=hx(text),shown=hx(shown),registry=hx(bank),archive=hx(mem),prior=sum(x['at']<i for x in sel),
         inputs=fee['inp'],outputs=fee['out'],padded=fee['padded'],maxout=max(len(r[2])for r in text.values()),
         maxin=max(len(r[1])for r in text.values()))
    return text,plan,records
def questions(a,i):
    sets=seq(a.order)[0:i+1]if i==7 else [seq(a.order)[i]]
    questions=sum([released(s,'public')for s in sets],[])
    assert len(questions)==len({x['key']for x in questions})
    if i==7:assert len(questions)==520
    assert not {x['dialogue']for x in questions}&{x['dialogue']for x in state(a.order,i)[1]}
    msgs={};routes={}
    for x in questions:
        msg,info=render(a,i,x,False)
        k=hx(msg)
        assert msgs.setdefault(k,msg)==msg
        routes[x['key']]=dict(prompt=k,**info)
    return msgs,routes
def test(model,orders,policies):
    tr=panel.FixedSize(t.tokenizer(model));results={};checks={}
    for o in orders:
        for v in policies:
            a=config(model,o,v);bins=[]
            for i in range(8):
                _,__,bill=practice(tr,a,i)
                msgs,routes=questions(a,i)
                sizes=[len(gen.prepare(tr,msg))for msg in msgs.values()]
                assert max(sizes)+CAP<=3950
                bins.append(dict(train=bill,ask=dict(messages=hx(msgs),requests=hx(routes),maxin=max(sizes),n=len(routes))))
                if v not in ('P','S'):
                    same={k:bill[k]for k in ('registry','archive','steps','schedule','targets','admitted','old','outputs')}
                    assert checks.setdefault((o,a.sample,i),same)==same
            print(model,o,v,'max',max(z['train']['maxout']for z in bins),max(z['ask']['maxin']for z in bins),'input',sum(z['train']['inputs']for z in bins),flush=True)
            results[o+v]=bins
    tr.check()
    return results
def run(mode,*args):
    assert mode=='check'
    m,orders,*policies=args
    sig=pins(m)
    r=test(m,orders,policies)
    assert sig==pins(m)
    j=os.environ['SLURM_JOB_ID']
    print('verified',put(OUT/(j+'.json'),dict(job=j,pins=sig,material=r)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

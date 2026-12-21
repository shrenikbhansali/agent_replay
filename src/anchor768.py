"""A disjoint four-tool permutation with the assessed names held at fixed positions."""
import sqlite3,sys,os,collections,itertools,functools
import curr727 as train
import extend745 as data
from curr727 import ROOT,Path,t,panel,gen,hx,sha,load,put,tokenize,old,NS,code,memory,BALANCED,PAIRED
OUT=ROOT/'results/program/768'
DOC=ROOT/'notes/768_pre.md'
SEEDS={'1':47745}
VARS=('P','S')
CELLS=PAIRED+('B',)
def config(m,o,v):
    assert m in ('olmo1','olmo7')and len(o)==2 and o[0]in VARS and o[1]in SEEDS and v in CELLS
    return NS(m=m,order=o,policy=v,seed=SEEDS[o[1]],batch=16,passes=2,lr=.0001,rank=8,cap=160)
def pins(m):
    assert load(data.LOCK)['pins']==data.pins()
    z=train.pins(m)
    for k in [Path(__file__),Path(data.__file__),DOC,data.PLAN,data.LOCK,train.loc(m)]:
        z['files'][str(k.resolve().relative_to(ROOT))]=sha(k)
    return z
def loc(m):return OUT/(m+'.json')
@functools.lru_cache(None)
def control():
    moved=sorted(x for row in train.plan(0)[:2]for x in row[2:])
    guard=sorted(train.plan(0)[2][2:])
    assert len(set(moved+guard))==6
    return moved,guard
def assignments(v):
    d=train.assignments(v)
    for zone in control():
        for name in zone:assert d.pop(hx(name))['stage']==0
    assert len(d)==30
    return d
@functools.lru_cache(None)
def layout(kind,i,b):
    names=old.state(i)[0];moved,guard=control()
    rest=[x for x in names if x not in moved+guard]
    assert kind in VARS and b in (0,1)
    section=moved if b else moved[::-1]
    shown=section+guard+rest if kind=='P'else rest+guard+section
    assert sorted(shown)==names
    return shown
def render(kind,i,q,b):return old.message(q,layout(kind,i,b),[])
def dispatch(i,v):
    a=train.dispatch(i,v);c=train.dispatch(i,'B')
    moved,guard=control()
    omit={x['key']for x in memory(i-1)if x['action']in moved+guard}
    out=[]
    for s,w in zip(a,c,strict=True):
        assert [k for k,b in s]==[k for k,b in w]
        line=[(k,b0 if k in omit else b)for (k,b),(k0,b0)in zip(s,w,strict=True)]
        assert sum(b for k,b in line)==8
        out.append(line)
    return out
def positions(tok,kind,i,q,minus,plus):
    """Check each token outside the four changed lines by matching decoded prefix and suffix."""
    assert collections.Counter(minus)==collections.Counter(plus)
    changed=[j for j,(a,b)in enumerate(zip(minus,plus,strict=True))if a!=b]
    assert changed
    first,last=min(changed),max(changed)
    def decode(ids):return tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    head=decode(plus[:first]);tail=decode(plus[last+1:])
    assert head==decode(minus[:first])and tail==decode(minus[last+1:])
    apis=layout(kind,i,1);mark='\nAvailable APIs, one per line:\n'
    prefix=gen.chat(tok,render(kind,i,q,1)).split(mark,1)[0]+mark
    block='\n'.join(apis[4:]if kind=='P'else apis[:-4])
    if kind=='P':
        assert head.startswith(prefix) and ('\n'+block+'\nRequest: '+q+'\nCall:')in tail
    else:
        assert head.startswith(prefix+block+'\n')and ('\nRequest: '+q+'\nCall:')in tail
    for b,xx in enumerate((minus,plus)):
        text=gen.chat(tok,render(kind,i,q,b))
        assert text==decode(xx)==head+decode(xx[first:last+1])+tail
    return first,last,len(changed)

def practice(a,i,base):
    idx,data=base
    raw=dispatch(i,a.policy)
    groups=[[code(k,b)for k,b in g]for g in raw]
    picked={z:data[z]for z in sorted({k for group in groups for k in group})}
    tags=[[k for k,b in g]for g in raw];flags=[[b for k,b in g]for g in raw]
    targets=[[data[code(k,b)][2]for k,b in g]for g in raw]
    costs=collections.Counter()
    for group in groups:costs.update(t.batchcost([picked[z]for z in group]))
    practice=[(idx[k],b)for g in raw for k,b in g]
    fresh=[b for x,b in practice if x['at']==i];earlier=[b for x,b in practice if x['at']<i]
    assert len(fresh)==2*len(old.state(i)[2])
    assert len(earlier)==(len(fresh)if i else 0)
    assert costs['n']==len(groups)*16==len(practice)
    assert len(tags)%2==0
    if a.policy in BALANCED:
        assert sum(fresh)*2==len(fresh)and sum(earlier)*2==len(earlier)
        assert all(sum(row)==8 for row in flags)
        newcounts=collections.Counter((x['key'],b)for x,b in practice if x['at']==i)
        assert len(newcounts)==len(fresh)and set(newcounts.values())=={1}
    if a.policy in PAIRED:
        pairs=assignments(a.policy)
        for x,b in practice:
            if x['at']<i and hx(x['action'])in pairs:assert b==int(pairs[hx(x['action'])]['sign']>0)
    allowed=set(assignments('X1'))
    balance=collections.Counter((x['key'],b)for x,b in practice if x['at']<i and hx(x['action'])not in allowed)
    assert all(balance[k,b]==balance[k,1-b] for k,b in balance)
    if a.policy=='B':
        count=collections.Counter(practice_key for g in raw for practice_key in g)
        assert all(count[k,b]==count[k,1-b]for k,b in count)
    meta=dict(stage=i,policy=a.policy,steps=len(groups),new=len(fresh),old=len(earlier),capacity=len(memory(i)),
        inventory=len(old.state(i)[0]),fresh_display=sum(fresh),earlier_display=sum(earlier),
        n=costs['n'],inputs=costs['inp'],outputs=costs['out'],padded=costs['padded'],
        history=hx(memory(i)),order=hx(tags),labels=hx(targets),mask=hx(flags),tensors=hx(picked),schedule=hx(groups),
        multiset=hx([sorted(g)for g in flags]),distinct=len(set(k for row in tags for k in row)))
    return picked,groups,meta
def cache(tok,i,kind):
    raw=old.state(i)[2]+train.memory(i-1)
    ids={x['key']:x for x in raw};assert len(ids)==len(raw)
    work=[(code(k,b),render(kind,i,x['q'],b),old.call(x))for k,x in sorted(ids.items())for b in (0,1)]
    table={x[0]:x for x in tokenize(tok,work)}
    assert len(table)==len(work)
    for k in ids:assert table[code(k,1)][2]==table[code(k,0)][2]
    return ids,table
def questions(a,i):
    assert i==3
    msgs={};links={}
    for x in data.fetch('questions'):
        assert set(x)=={'key','q'};k=x['key']
        assert k not in links
        links[k]={}
        for name,b in zip(train.EVAL,(1,0),strict=True):
            text=render(a.order[0],i,x['q'],b);h=hx(text)
            assert msgs.setdefault(h,text)==text
            links[k][name]=h
    assert len(links)==sum(load(data.LOCK)['counts'].values())and len(msgs)==2*len(links)
    return msgs,links
def run(m):
    p=pins(m);tok=panel.FixedSize(t.tokenizer(m));allfees={};reads={};inventory={}
    for kind in VARS:
        fees=collections.defaultdict(list);diagnostics=[]
        for i in range(4):
            base=cache(tok,i,kind);fixed={};sets={};counts={}
            offset=collections.Counter(positions(tok,kind,i,x['q'],base[1][code(k,0)][1],base[1][code(k,1)][1])for k,x in base[0].items())
            assert len(offset)==1
            diagnostics.append(dict(n=len(base[0]),offset=list(offset)[0]))
            for v in CELLS:
                a=config(m,kind+'1',v)
                d,steps,z=practice(a,i,base);fees[v].append(z)
                common={f:z[f]for f in ('steps','new','old','n','inputs','outputs','padded','labels','history','order',
                                           'fresh_display','earlier_display','multiset')}
                if i==0:common.update(schedule=z['schedule'],tensors=z['tensors'])
                assert fixed.setdefault('all',common)==common
                wave=dispatch(i,v)
                tags=hx([[(k,b)for k,b in row if base[0][k]['at']==i]for row in wave])
                assert fixed.setdefault('incoming',tags)==tags
        allfees[kind]=fees;inventory[kind]=diagnostics
        msgs,links=questions(a,3)
        seq=tok([gen.chat(tok,x)for x in msgs.values()],add_special_tokens=False).input_ids
        mapping=dict(zip(msgs,seq,strict=True))
        for item in data.fetch('questions'):
            r=links[item['key']]
            assert positions(tok,kind,3,item['q'],mapping[r['blank']],mapping[r['full']])==diagnostics[-1]['offset']
        assert max(map(len,seq))+a.cap<3950
        reads[kind]=dict(msgs=hx(msgs),links=hx(links),n=len(msgs),tokens=sum(map(len,seq)))
        print(m,kind,len(links),diagnostics,flush=True)
    assign={v:assignments(v)for v in train.PAIRED}
    assert all(len(v)==30 for v in assign.values())
    tok.check();assert p==pins(m)
    print('verified',put(loc(m),dict(controls=[[hx(n)for n in zone]for zone in control()],sig=p,read=reads,assign=assign,bills=allfees,token_bag=inventory,job=os.environ['SLURM_JOB_ID'])))
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])

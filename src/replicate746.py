"""Independent STE probes of familiarity with a list versus an ordering of the same list."""
import sqlite3,sys,os,collections,itertools
import curr727 as train
import extend745 as data
from curr727 import ROOT,Path,t,panel,gen,hx,sha,load,put,tokenize,old,NS,code,practice
OUT=ROOT/'results/program/746'
SEEDS={'1':17745,'2':27745,'3':37745}
VARS=('A','O')
CELLS=train.PAIRED+('B',)
def config(m,o,v):
    assert m in t.NAMES and len(o)==2 and o[0]in VARS and o[1]in SEEDS and v in CELLS
    assert o[1]=='1'or m=='olmo7'
    return NS(m=m,order=o,policy=v,seed=SEEDS[o[1]],batch=16,passes=2,lr=.0001,rank=8,cap=160)
def pins(m):
    assert load(data.LOCK)['pins']==data.pins()
    z=train.pins(m)
    paths=[Path(__file__),Path(data.__file__),data.PLAN,data.LOCK]
    if m in ('olmo1','olmo7'):paths.append(train.loc(m))
    for k in paths:z['files'][str(k.resolve().relative_to(ROOT))]=sha(k)
    return z
def loc(m):return OUT/(m+'.json')
def render(kind,i,q,b):
    assert kind in VARS
    names=old.state(i)[0]
    if kind=='A':
        text=old.message(q,names if b else [],[])
        assert text==train.example(i,dict(q=q),b)
        return text
    shown=names if b else names[::-1]
    assert sorted(shown)==names
    return old.message(q,shown,[])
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
            for k in base[0]:
                counter=[]
                for b in (0,1):
                    token=base[1][code(k,b)][1]
                    counts[code(k,b)]=collections.Counter(token)
                    counter.append(counts[code(k,b)])
                sets[k]=tuple(sorted((counter[1]-counter[0]).items())),tuple(sorted((counter[0]-counter[1]).items()))
            # Equal token-count differences across records guarantee fixed multisets in each counterbalanced batch.
            assert len(set(sets.values()))==1
            plus,minus=next(iter(sets.values()))
            diagnostics.append(dict(n=len(sets),positive=sum(v for _,v in plus),negative=sum(v for _,v in minus),
                                    changed=sum(1 for k in sets if base[1][code(k,0)][1]!=base[1][code(k,1)][1])))
            for v in CELLS:
                a=config(m,kind+'1',v)
                d,steps,z=practice(a,i,base);fees[v].append(z)
                common={f:z[f]for f in ('steps','new','old','n','inputs','outputs','labels','history','order',
                                           'fresh_display','earlier_display','multiset')}
                if i==0:common.update(schedule=z['schedule'],tensors=z['tensors'])
                assert fixed.setdefault('all',common)==common
                wave=train.dispatch(i,v)
                tags=hx([[(k,b)for k,b in row if base[0][k]['at']==i]for row in wave])
                assert fixed.setdefault('incoming',tags)==tags
                if kind=='A'and m in ('olmo1','olmo7'):
                    assert z==load(train.loc(m))['bills'][v][i]
        allfees[kind]=fees;inventory[kind]=diagnostics
        msgs,links=questions(a,3)
        seq=tok([gen.chat(tok,x)for x in msgs.values()],add_special_tokens=False).input_ids
        assert max(map(len,seq))+a.cap<3950
        reads[kind]=dict(msgs=hx(msgs),links=hx(links),n=len(msgs),tokens=sum(map(len,seq)))
        print(m,kind,len(links),diagnostics,flush=True)
    assign={v:train.assignments(v)for v in train.PAIRED}
    assert all(len(v)==36 for v in assign.values())
    tok.check();assert p==pins(m)
    print('verified',put(loc(m),dict(sig=p,read=reads,assign=assign,bills=allfees,token_bag=inventory,job=os.environ['SLURM_JOB_ID'])))
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])

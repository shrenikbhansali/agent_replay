"""Assign identical replay pairs to two displays. No assessment calls or references enter rehearsal."""
import sqlite3,sys,os,math,collections,functools,itertools,json
from types import SimpleNamespace as NS
import prompt710 as old
from prompt710 import ROOT,Path,hx,sha,put,load,gen,t,panel,split,tokenize
DOC=ROOT/'notes/727_pre.md'
OUT=ROOT/'results/program/727'
SEED=16727
PAIRED=('X1','Y1','X2','Y2','X3','Y3')
BALANCED=PAIRED+('B','R','I')
CELLS=BALANCED+('F','Z','Q','E')
EVAL=('full','blank')
def config(m,o,v):
    assert m in ('olmo1','olmo7')and o=='0'and v in CELLS
    return NS(m=m,order=o,policy=v,seed=old.SEED,batch=16,passes=2,lr=.0001,rank=8,cap=160)
def pins(m):
    d=old.pins(m)
    for f in [Path(__file__),DOC]:
        d['files'][str(f.relative_to(ROOT))]=sha(f)
    return d
def coin(*keys):return int(hx([SEED,*keys])[:12],16)%2
def order(values,*keys):
    return sorted(values,key=lambda x:hx([SEED,*keys,x]))
@functools.lru_cache(None)
def library(j):
    names=order(old.get('menu',j),'name',j)
    local=old.state(j)[2]
    byid={x['key']:x for x in local}
    assert len(byid)==len(local)
    store={}
    for nm in names:
        keys=[k for k,x in byid.items()if x['action']==nm]
        assert len(keys)==24
        store[nm]=[byid[k]for k in order(keys,'memory',j)[:2]]
    assert 2*len(names)==len({x['key']for v in store.values()for x in v})
    return store
@functools.lru_cache(None)
def plan(j):
    menus=list(library(j))
    out=[]
    for z in range(0,len(menus),2):
        a=menus[z]
        b=menus[z+1]if z+1<len(menus)else a
        out.append((j,z//2,a,b))
    return out
def sign(v,j,pair):
    assert v in PAIRED
    return (2*coin('assignment',v[1],j,pair)-1)*(1 if v[0]=='X'else -1)
def assignments(v):
    assert v in PAIRED
    return {hx(name):dict(stage=j,pair=g,sign=s)
            for j in range(3)for _,g,a,b in plan(j)if a!=b
            for name,s in [(a,sign(v,j,g)),(b,-sign(v,j,g))]}
@functools.lru_cache(None)
def memory(i):
    return [x for j in range(i+1)for items in library(j).values()for x in items]
@functools.lru_cache(None)
def pool(i):
    known=memory(i-1)
    pairs=[]
    for j in range(i):
        for _,k,a,b in plan(j):
            left,right=library(j)[a],library(j)[b]
            for h in range(2 if a!=b else 1):
                u=left[h];v=right[h if a!=b else 1]
                pairs.append((j,k,h,a==b,u['key'],v['key']))
    assert sorted(q for p in pairs for q in p[-2:])==sorted(x['key']for x in known)
    return pairs
def schedules(i):
    new=old.state(i)[2]
    width=8 if i else 16
    assert len(new)%width==0
    ordernew=order([x['key']for x in new],'incoming',i)
    if i:
        candidates=pool(i)
        assert len(candidates)==len(memory(i-1))//2
        need=len(new)//2
        pairs=[u for j in range(math.ceil(need/len(candidates)))for u in order(candidates,'load',i,j)][:need]
    else:pairs=[]
    units=[(ordernew[z:z+width],pairs[z//2:z//2+4])for z in range(0,len(new),width)]
    assert all(len(x)+2*len(y)==16 for x,y in units)
    return units
def view(v,first,bit):
    if v=='F':return 1
    if v=='Z':return 0
    if v=='Q':return int(first)
    if v=='E':return int(not first)
    assert v in BALANCED
    return bit
def dispatch(i,v):
    units=schedules(i)
    rows=[]
    for epoch in (0,1):
        for u in order(range(len(units)),'step',i,epoch):
            new,prior=units[u]
            step=[(k,view(v,True,(z%2)^epoch),True)for z,k in enumerate(new)]
            for t0,(j,p,h,fixed,left,right)in enumerate(prior):
                b=coin('replay',i,u,t0)^epoch
                if fixed:pass
                elif v in PAIRED:b=int(sign(v,j,p)>0)
                elif v=='I':b=h^coin('individual',j,p)
                elif v=='R':b=coin('random',i,u,t0,epoch)
                step.extend([(left,view(v,False,b),False),(right,view(v,False,1-b),False)])
            assert v not in BALANCED or sum(b for k,b,z in step)==8
            rows.append([(step[j][0],step[j][1])for j in order(range(len(step)),'row',i,epoch,u)])
    return rows
def code(k,b):
    assert b in (0,1);return k+'.'+str(b)
def example(i,x,b):
    return old.message(x['q'],old.state(i)[0]if b else [],[])
def questions(a,i):
    assert i==3
    msgs={};routes={}
    for j in range(i+1):
        for q in old.get('public',j):
            assert set(q)=={'key','q'}
            k=q['key'];assert k not in routes
            routes[k]={}
            for name,b in zip(EVAL,[1,0]):
                text=example(i,q,b);key=hx(text)
                assert msgs.setdefault(key,text)==text
                routes[k][name]=key
    assert len(routes)==800 and {p for z in routes.values()for p in z.values()}==set(msgs)
    return msgs,routes
def cache(tok,i):
    rows=old.state(i)[2]+memory(i-1)
    ids={x['key']:x for x in rows}
    assert len(ids)==len(rows)
    work=[(code(k,b),example(i,x,b),old.call(x))for k,x in sorted(ids.items())for b in (0,1)]
    data={x[0]:x for x in tokenize(tok,work)}
    assert len(data)==2*len(rows)
    for k in ids:assert data[code(k,1)][2]==data[code(k,0)][2]
    return ids,data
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
    if a.policy=='B':
        count=collections.Counter(practice_key for g in raw for practice_key in g)
        assert all(count[k,b]==count[k,1-b]for k,b in count)
    meta=dict(stage=i,policy=a.policy,steps=len(groups),new=len(fresh),old=len(earlier),capacity=len(memory(i)),
        inventory=len(old.state(i)[0]),fresh_display=sum(fresh),earlier_display=sum(earlier),
        n=costs['n'],inputs=costs['inp'],outputs=costs['out'],padded=costs['padded'],
        history=hx(memory(i)),order=hx(tags),labels=hx(targets),mask=hx(flags),tensors=hx(picked),schedule=hx(groups),
        multiset=hx([sorted(g)for g in flags]),distinct=len(set(k for row in tags for k in row)))
    return picked,groups,meta
def loc(m):return OUT/(m+'.json')
def run(m):
    sig=pins(m);tok=panel.FixedSize(t.tokenizer(m))
    allfees=collections.defaultdict(list)
    assert len(memory(3))==100
    for i in range(4):
        base=cache(tok,i);fixed={};shared={};twin={};before={}
        for v in CELLS:
            a=config(m,'0',v)
            data,steps,z=practice(a,i,base);allfees[v].append(z)
            for field in ('n','steps','old','new','distinct','outputs','labels','history','order'):
                assert fixed.setdefault(field,z[field])==z[field]
            if v in BALANCED:
                for field in ('inputs','fresh_display','earlier_display','multiset'):
                    assert shared.setdefault(field,z[field])==z[field]
                if i==0:assert before.setdefault('inputs',z)==dict(z,policy=before['inputs']['policy'])
                rr=dispatch(i,v)
                prefix=hx([[(k,b)for k,b in row if base[0][k]['at']==i]for row in rr])
                assert twin.setdefault('fresh',prefix)==prefix
        print(i,fixed['steps'],fixed['new'],fixed['old'],shared['inputs'],flush=True)
    for v,vals in allfees.items():
        assert [sum(x[k]for x in vals)for k in ['steps','new','old']]==[264,2400,1824]
    assign={v:assignments(v)for v in PAIRED}
    assert len({hx(x)for x in assign.values()})==len(PAIRED)
    for j in '123':
        xx,yy=assign['X'+j],assign['Y'+j]
        assert len(xx)==len(yy)==36
        assert all(xx[k]['sign']==-yy[k]['sign']for k in xx)
    msg,links=questions(a,3)
    seq=tok([gen.chat(tok,x)for x in msg.values()],add_special_tokens=False).input_ids
    assert max(map(len,seq))+a.cap<3950
    read=dict(msgs=hx(msg),links=hx(links),n=len(msg),tokens=sum(map(len,seq)))
    tok.check()
    assert pins(m)==sig
    print('verified',put(loc(m),dict(sig=sig,bills=allfees,assign=assign,read=read,job=os.environ['SLURM_JOB_ID'])))
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])

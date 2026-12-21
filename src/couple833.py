"""Can joint exposure matter after blocking both main effects within every optimizer step?"""
import sqlite3,sys,os,collections,itertools,functools,time
import delay738 as basic
from delay738 import ROOT,Path,old,load,put,sha,hx,t,gen,panel,tokenize,design,memory,code,cache,questions,VIEWS
DOC=ROOT/'notes/833_pre.md'
OUT=ROOT/'results/program/833'
ARMS=design.PAIRED+('B',)
PAIR={1:'DL',-1:'FR'}
def config(m,o,v):
    assert v in ARMS and m in ('olmo7','olmo1')
    return basic.config(m,o,v)
def loc(m):return OUT/(m+'.json')
def pins(m):
    sig=basic.pins(m)
    assert sig==load(basic.loc(m))['sig']
    for f in (basic.loc(m),Path(basic.__file__),DOC,Path(__file__)):
        sig['files'][str(f.resolve().relative_to(ROOT))]=sha(f)
    return sig
def order(rows,*keys):return sorted(rows,key=lambda x:hx(['couple833',*keys,x]))
def sign(*keys):return 1 if int(hx(['couple833','sign',*keys])[-1],16)%2 else -1
@functools.lru_cache(None)
def units(i):
    fresh=[]
    for name,store in design.library(i).items():
        main=[x['key']for x in store]
        same=order([x['key']for x in old.state(i)[2]if x['action']==name and x['key']not in main],'same',i,name)
        assert len(main)==2 and len(same)==22
        fresh.append((main[0],main[1]))
        fresh.extend(list(zip(same[::2],same[1::2],strict=True)))
    fresh=order(fresh,'incoming',i)
    n=2 if i else 4
    prior=[pair for _,block in design.schedules(i)for pair in block]
    assert len(fresh)%n==0 and len(prior)==(len(fresh)if i else 0)
    return [(fresh[z:z+n],prior[z:z+n])for z in range(0,len(fresh),n)]
@functools.lru_cache(None)
def dispatch(i,v):
    assert v in ARMS
    steps=[];occ=collections.Counter()
    for j,(intro,oldpairs)in enumerate(units(i)):
        rows=[]
        for a,b in intro:
            s=sign('at-intro',a)
            rows.extend([(a,s),(b,-s)])
        for stage,pair,member,fixed,left,right in oldpairs:
            u=(stage,pair,member)
            if fixed or v=='B':
                s=sign('balanced',i,left)*(-1)**occ[u]
            else:s=design.sign(v,stage,pair)
            occ[u]+=1
            rows.extend([(left,s),(right,-s)])
        assert len(rows)==8 and sum(p for _,p in rows)==0
        rows=sorted(rows,key=lambda p:hx(['slot833',i,j,p[0]]))
        slots=[];out=[]
        for k,s in rows:
            views=PAIR[s]
            if sign('flip',i,j,k)==1:views=views[::-1]
            for z,h in enumerate(views):
                slots.append(hx([i,j,k,z]));out.append((k,h))
        assert len(set(slots))==16
        steps.append([out[k]for k in sorted(range(len(out)),key=slots.__getitem__)])
    assert [len(set(k for k,_ in g))for g in steps]==[8]*len(steps)
    return steps
def practice(a,i,base):
    idx,table=base;v=a.policy
    rows=dispatch(i,v)
    tags=[[k for k,b in g]for g in rows]
    steps=[[code(k,b)for k,b in g]for g in rows]
    target=[[table[k][2]for k in g]for g in steps]
    bill=collections.Counter();times=collections.defaultdict(collections.Counter)
    group=collections.defaultdict(collections.Counter)
    seen=collections.defaultdict(collections.Counter)
    normalized=[];orientation=[]
    policies=design.assignments(v)if v in design.PAIRED else {}
    for j,g in enumerate(rows):
        c=collections.Counter(h for _,h in g)
        assert set(c)==set(VIEWS)and set(c.values())=={4}
        split=collections.defaultdict(list)
        for k,h in g:
            x=idx[k];fresh=x['at']==i
            split[k].append(h);times[k][h]+=1
            group['new'if fresh else'old'][h]+=1
            seen[x['action']][h]+=1
        for k,ls in split.items():
            assert len(ls)==2 and set(ls)in ({'F','R'},{'D','L'})
            assert sum(h in 'FL'for h in ls)==sum(h in 'RL'for h in ls)==1
            s=1 if 'D'in ls else -1
            x=idx[k];nm=hx(x['action'])
            if x['at']<i and nm in policies:assert s==policies[nm]['sign']
            orientation.append((j,k,s))
        q=t.batchcost([table[e]for e in steps[j]])
        assert q['n']==16
        bill.update(q);normalized.append((q['inp'],q['out']))
    for h in ('new','old'):
        c=group[h]
        assert all(c[z]==(4 if not i and h=='new'else 2 if i else 0)*len(steps)for z in VIEWS)
    allkeys=collections.Counter(x for batch in tags for x in batch)
    ref=collections.Counter(k for batch in design.dispatch(i,'B')for k,b in batch)
    assert allkeys==ref
    for k,g in times.items():
        assert g['D']==g['L']and g['F']==g['R']
        if idx[k]['at']==i:assert sum(g.values())==2
        if v=='B':assert abs(g['D']-g['F'])<=1
    for nm,store in design.library(i).items():
        assert all(seen[nm][h]==12 for h in VIEWS)
        assert sorted(h for x in store for h in times[x['key']])==sorted(VIEWS)
    use={k:table[k]for k in sorted(set(itertools.chain.from_iterable(steps)))}
    record=dict(stage=i,policy=v,steps=len(steps),new=sum(group['new'].values()),old=sum(group['old'].values()),
       capacity=len(memory(i)),inventory=len(old.state(i)[0]),n=bill['n'],inputs=bill['inp'],outputs=bill['out'],padded=bill['padded'],
       history=hx(memory(i)),order=hx(tags),labels=hx(target),tensors=hx(use),schedule=hx(steps),signs=hx(orientation),
       lengths=hx(normalized),distinct=len(allkeys),ages={k:dict(v)for k,v in group.items()})
    return use,steps,record
def run(m):
    tr=panel.FixedSize(t.tokenizer(m));p=pins(m)
    previous=load(basic.loc(m))
    stats=collections.defaultdict(list);reads=[];tic=time.monotonic()
    for i in range(4):
        idx,table=cache(tr,i);common=None
        for k in idx:
            def tokens(a,b):return collections.Counter(table[code(k,a)][1]+table[code(k,b)][1])
            assert tokens('D','L')==tokens('F','R'),(i,k)
        for v in ARMS:
            a=config(m,'0',v)
            _,__,bill=practice(a,i,(idx,table))
            stats[v].append(bill)
            ref=previous['bills']['B'][i]
            for key in ('history','steps','n','new','old','outputs','distinct'):assert bill[key]==ref[key]
            value={k:z for k,z in bill.items()if k not in ('policy','padded','tensors','schedule','signs')}
            if common is None:common=value
            assert common==value
        msg,routes=questions(a,i)
        widths=[len(gen.prepare(tr,x))for x in msg.values()]
        verify=dict(data=hx(msg),index=hx(routes),n=len(routes),distinct=len(msg),inputs=sum(widths),maxin=max(widths))
        assert verify==previous['reads'][i];reads.append(verify)
        print(m,i,bill['n'],bill['inputs'],bill['outputs'],round(time.monotonic()-tic,2),flush=True)
    assert all(sum(x['steps']for x in budgets)==264 for budgets in stats.values())
    tr.check();assert p==pins(m)
    print('verified',put(loc(m),dict(job=os.environ['SLURM_JOB_ID'],sig=p,bills=stats,reads=reads)))
if __name__=='__main__':
    os.umask(0o077)
    for m in sys.argv[1:]:run(m)

"""Falsification test from fixed incoming weights. Align or reassign the same demonstration blocks."""
import sqlite3,os,sys,functools,collections,itertools,time
import serve739 as frozen
from serve739 import ROOT,Path,hx,sha,put,load,src,t,gen,panel
from delay738 import old,tokenize,design,normal,call,NS
OUT=ROOT/'results/program/759'
DOC=ROOT/'notes/759_pre.md'
ARMS=('D','R','Q','E','B','RD','DR','P','J','K')
VIEWS=('D','R')
def config(m,v):
    assert m in ('olmo1','olmo7') and v in ARMS
    a=src.config(m,'0','B')
    a.policy=v
    return a
def parent(m):return src.config(m,'0','B')
def path(m):return OUT/(m+'.json')
def pins(m):
    a=parent(m);z=frozen.pins(a)
    for p in (Path(__file__),DOC,Path(frozen.__file__),frozen.dest(a)/'checked.json'):
        z['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return z
@functools.lru_cache(None)
def origin(m):
    a=parent(m)
    _,z,stamp=frozen.access(a)
    d=frozen.folder(a,z['job'])
    return d,z,stamp
def start(m,i):
    assert 1<=i<=3
    d,z,s=origin(m)
    p=frozen.path(d,i-1);assert sha(p)==z['adapters'][i-1]
    return p,z['adapters'][i-1]
def assign(ids,rows,near,i,b,half):
    # Weighted perfect matching by bitmask DP over eight positions. The original matching is always feasible.
    assert len(ids)==8
    signatures=[tuple(x['key']for x in near[k])for k in ids]
    recipient=[normal(rows[k]['q'])for k in ids]
    includes=[{normal(x['q'])for x in near[k]}for k in ids]
    assert all(q not in inc for q,inc in zip(recipient,includes,strict=True))
    cost=[[(-999 if q in includes[j]else 10*int(signatures[r]!=signatures[j])+int(j!=r))for j in range(8)]for r,q in enumerate(recipient)]
    perm=sorted(range(8),key=lambda j:hx(['tie759',i,b,half,j]))
    @functools.lru_cache(None)
    def best(mask):
        if mask==255:return 0,()
        r=mask.bit_count()
        win=-1;choice=()
        for j in perm:
            if (mask>>j)&1 or cost[r][j]<0:continue
            val,path=best(mask|(1<<j))
            if val<0:continue
            if val+cost[r][j]>win:
                win=val+cost[r][j];choice=(j,)+path
        return win,choice
    opt,order=best(0)
    best.cache_clear()
    assert opt>=0 and len(set(order))==8
    assert all(cost[r][j]>=0 for r,j in enumerate(order))
    return [ids[j]for j in order]
@functools.lru_cache(None)
def routing(i):
    assert i in (1,2,3)
    data=old.state(i)[2]+src.memory(i-1)
    rows={x['key']:x for x in data}
    near={k:src.rank(i,x['q'])for k,x in rows.items()}
    steps=design.dispatch(i,'B')
    assert len(steps)==[0,78,72,78][i]
    plan=[]
    for j,block in enumerate(steps):
        assigned={}
        for status in (0,1):
            positions=[l for l,(k,b)in enumerate(block)if int(rows[k]['at']==i)==status]
            subset=[block[l][0]for l in positions]
            order=assign(subset,rows,near,i,j,status)
            assert sorted(order)==sorted(subset)
            for l,q in zip(positions,order,strict=True):
                k,b=block[l]
                assert all(x['key']!=k and normal(x['q'])!=normal(rows[k]['q'])for x in near[q])
                assigned[l]=q
        assert len(assigned)==len(block)==16
        plan.append([(k,b,assigned[l],int(rows[k]['at']==i))for l,(k,b)in enumerate(block)])
    return rows,near,plan
def key(k,z):return k+'.'+(z or 'empty')
def schedule(i,v):
    rows,near,plan=routing(i)
    count=collections.Counter()
    batches=[]
    for j,block in enumerate(plan):
        epoch=2*j//len(plan);group=[]
        for k,b,y,new in block:
            show=(v in ('R','P','J','K')or v=='Q'and new or v=='E'and not new or v=='B'and b or
                 v=='RD'and epoch==0 or v=='DR'and epoch==1)
            move=v=='P'or v=='J'and not new or v=='K'and new
            use=(y if move else k)if show else None
            tag='new_'if new else'old_'
            count[tag+'n']+=1
            if use:
                ids=[x['key']for x in near[use]]
                assert k not in ids
                count[tag+'blocks']+=1
                count[tag+'changed']+=int(ids!=[x['key']for x in near[k]])
                count[tag+'hit']+=int(any(x['action']==rows[k]['action']for x in near[use]))
                count[tag+'copy']+=int(any(call(x)==call(rows[k])for x in near[use]))
            group.append((k,use))
        if v in ('P','R','J','K'):
            for status in (0,1):
                members=[l for l,q in enumerate(block)if q[-1]==status]
                assert sorted(group[l][1]for l in members)==sorted(block[l][0]for l in members)
        batches.append(group)
    assert count['new_n']==count['old_n']==8*len(batches)
    return batches,{g+'_'+c:count[g+'_'+c]for g in ('new','old')for c in ('n','blocks','changed','hit','copy')}
def prepare(tr,i,v):
    rows,near,plans=routing(i)
    sel,balance=schedule(i,v)
    material={};sources={}
    for k,z in itertools.chain.from_iterable(sel):
        u=key(k,z);x=rows[k]
        if u in material:continue
        demos=near[z]if z else []
        msg=old.message(x['q'],[],demos)
        material[u]=u,msg,call(x)
        sources[u]=[x['key']for x in demos]
    txt={x[0]:x for x in tokenize(tr,list(material.values()))}
    steps=[[key(k,z)for k,z in block]for block in sel]
    batch=[t.batchcost([txt[u]for u in step])for step in steps]
    fee=collections.Counter()
    for x in batch:fee.update(x)
    assert fee['n']==len(steps)*16
    assert all(0<len(x[2])<=160 and 0<len(x[1])+len(x[2])<3950 for x in txt.values())
    bill=dict(variant=v,stage=i+1,steps=len(steps),inputs=fee['inp'],outputs=fee['out'],padded=fee['padded'],
        distinct=len(txt),order=hx([[k for k,z in b]for b in sel]),labels=hx([[txt[u][2]for u in b]for b in steps]),
        prompts=hx(material),tokens=hx(txt),assignment=hx(sel),stepsizes=hx([x['inp']for x in batch]),
        shown=hx([sorted(sources[u]for u in b)for b in steps]),pairs=hx(sorted(itertools.chain.from_iterable(steps))),**balance)
    return txt,steps,bill
@functools.lru_cache(None)
def questions(i):
    queries=src.queries(i-1)
    retained={x['key']for x in src.memory(i)}
    users=[x for x in queries if x['key']not in retained]
    msgs={};routes={}
    for x in users:
        rec=routes[x['key']]={}
        for v in VIEWS:
            s=src.message(i,x['q'],v);sig=hx(s)
            assert msgs.setdefault(sig,s)==s
            rec[v]=sig
    assert len(routes)==len(users)==[0,400,592,800][i]and len(msgs)==2*len(users)
    return msgs,routes
def validate(m):
    assert not path(m).exists()
    job=os.environ['SLURM_JOB_ID'];tic=time.monotonic()
    a=parent(m);stamp=pins(m)
    read,z,cert=frozen.access(a)
    tr=panel.FixedSize(t.tokenizer(m))
    evidence=[];budgets={v:[]for v in ARMS}
    for i in (1,2,3):
        init,h=start(m,i);proof=z['bills'][i]['train']
        ref=src.cache(tr,i)
        for v in ARMS:
            txt,steps,bill=prepare(tr,i,v)
            for k in ('steps','order','labels','outputs'):assert proof[k]==bill[k],k
            if v in ('B','D','R','Q','E'):
                translated,batches,budget=src.practice(config(m,v),i,ref)
                assert len(batches)==len(steps)and all(txt[u][1:]==translated[y][1:]
                    for g,p in zip(steps,batches,strict=True)for u,y in zip(g,p,strict=True))
                for f in ('order','labels','steps','inputs','outputs','padded'):assert bill[f]==budget[f]
            budgets[v].append(bill)
        comp={v:b[-1]for v,b in budgets.items()}
        for k in ('shown','stepsizes','inputs'):assert len({comp[v][k]for v in ('R','P','J','K')})==1,k
        for k in ('pairs','inputs'):assert len({comp[v][k]for v in ('B','RD','DR')})==1,k
        msgs,routes=questions(i)
        before=read[i-1]
        assert all(before['routes'][k][v]==u for k,r in routes.items()for v,u in r.items())
        count={u:len(gen.prepare(tr,msg))for u,msg in msgs.items()}
        assert max(count.values())+a.cap<=3950
        assert all(before['proposals'][u]['digest']==hx(gen.prepare(tr,s))for u,s in msgs.items())
        evidence.append(dict(stage=i+1,initial=h,messages=hx(msgs),routing=hx(routes),reads=hx(count),n=len(routes),tokens=sum(count.values())))
        print('preflight',m,i,len(routes),comp['P']['old_changed'],comp['P']['new_changed'],round(time.monotonic()-tic,1),flush=True)
    tr.check()
    assert pins(m)==stamp
    print('verified',put(path(m),dict(job=job,model=m,pins=stamp,history=cert,serving=evidence,budgets=budgets))) 
if __name__=='__main__':
    os.umask(0o077);validate(*sys.argv[1:])

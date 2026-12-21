"""Same retained history. Change only which pair of examples is shown to the agent."""
import sqlite3,itertools,collections,functools,time,os,sys
import lookup800 as index
import serve739 as base
import joint674
from lookup800 import orig,ROOT,Path,hx,sha,put,load,normal
from delay738 import old,t,gen,tokenize,panel,code
OUT=ROOT/'results/program/807'
DOC=ROOT/'notes/807_pre.md'
AGENTS=('D','RW','LW','BW','RE','LE','BE')
RESTORE=AGENTS[:4]
FITS=AGENTS[4:]
DISPLAYS=('D','RW','RE','LW','LE')
def config(m,p):
    assert m in ('olmo7','olmo1')and p in AGENTS
    a=orig.config(m,'0',p[0]);a.agent=p
    return a
def legacy(a):
    assert a.agent in RESTORE
    return orig.config(a.m,'0',a.policy)
def loc(m):return OUT/(m+'.json')
def pins(m):
    p=orig.pins(m)
    for f in [Path(__file__),DOC,Path(index.__file__),index.OUT/'sealed.json',index.OUT/'rank.json',
              Path(base.__file__),Path(joint674.__file__),orig.loc(m)]:
        p['files'][str(f.resolve().relative_to(ROOT))]=sha(f)
    return p
@functools.lru_cache(None)
def ranks():return index.read()
@functools.lru_cache(None)
def prepare_bank(j):
    bank,req=index.sources(j)
    return {x['key']:x for x in bank},req
def fetch(j,k,q,kind):
    assert kind in ('W','E')
    bank,requests=prepare_bank(j)
    assert requests[k]==q
    chosen=[bank[u]for u in ranks()[0][j][k][kind]]
    assert len(chosen)==2 and all(z['key']!=k and z['at']<=j for z in chosen)
    return chosen
def message(j,k,q,form):
    assert form in DISPLAYS or form=='F'
    named=form[0]in ('L','F')
    advised=form[0]in ('R','L')
    return old.message(q,old.state(j)[0]if named else [],fetch(j,k,q,form[-1])if advised else [])
def cache(tr,j,kind):
    fit=old.state(j)[2]+(orig.memory(j-1)if j else [])
    idx={x['key']:x for x in fit}
    assert len(idx)==len(fit)
    work=[]
    for k,x in sorted(idx.items()):
        for v in orig.VIEWS:
            form=v+kind if v in ('R','L')else v
            msg=message(j,k,x['q'],form)
            if kind=='W':assert msg==orig.message(j,x['q'],v)
            work.append((code(k,v),msg,orig.call(x)))
    table={x[0]:x for x in tokenize(tr,work)}
    assert len(table)==len(work)
    for k in idx:
        assert len({tuple(table[code(k,v)][2])for v in orig.VIEWS})==1
        assert 0<len(table[code(k,'D')][2])<=160
    assert max(len(x[1])+len(x[2])for x in table.values())<3950
    return idx,table
def practice(a,j,cache_data):
    data,steps,fee=orig.practice(a,j,cache_data)
    was=load(orig.loc(a.m))['bills'][a.policy][j]
    if a.agent in RESTORE:assert was==fee
    # The schedule is of opaque IDs and display types. Even when E replaces W, targets do not change.
    assert all(was[k]==fee[k]for k in was if k not in ('tensors','inputs','padded'))
    return data,steps,fee
def observe(i):
    assert i in (0,1,2,3)
    if i>0:yield i,'after'
    if i<3:yield i+1,'before'
def slot(j,when):return str(j+1)+'_'+when
def questions(j):
    assert 1<=j<=3
    seen=orig.queries(j-1)
    msgs={};routes={}
    for x in seen:
        assert set(x)=={'key','q'}
        k=x['key'];q=x['q']
        assert k not in routes
        routes[k]={}
        for v in DISPLAYS:
            s=message(j,k,q,v);h=hx(s)
            assert msgs.setdefault(h,s)==s
            routes[k][v]=h
            if v in ('D','RW','LW'):assert s==orig.message(j,q,v[0])
    assert len(routes)==len(seen)==18*len(old.state(j)[0])
    assert 3*len(routes)<=len(msgs)<=5*len(routes)
    return msgs,routes
def prior(a):
    b=legacy(a)
    records,z,tag=base.access(b)
    modelpaths=[base.path(base.folder(b,z['job']),j)for j in range(4)]
    assert z['adapters']==list(map(sha,modelpaths))
    return modelpaths,records,z,tag
def verify(m):
    sig=pins(m);result=collections.defaultdict(list)
    tic=time.monotonic();tr=panel.FixedSize(t.tokenizer(m))
    previous={v:prior(config(m,v))[3]for v in RESTORE}
    trace={}
    for j in range(4):
        for rule in ('W','E'):
            pool=cache(tr,j,rule)
            for p in (RESTORE if rule=='W'else FITS):
                a=config(m,p)
                _,_,fee=practice(a,j,pool)
                result[p].append(fee)
        if j:
            msg,routes=questions(j)
            widths=[len(gen.prepare(tr,x))for x in msg.values()]
            assert max(widths)+160<=3950
            trace[str(j)]=dict(data=hx(msg),index=hx(routes),n=len(routes),distinct=len(msg),
                inputs=sum(widths),maxin=max(widths))
            print('checked',m,j,len(routes),len(msg),round(time.monotonic()-tic,2),flush=True)
    assert set(result)==set(AGENTS)
    assert all(len(y)==4 and sum(v['steps']for v in y)==264 for y in result.values())
    assert {sum(v['outputs']for v in y)for y in result.values()}=={sum(v['outputs']for v in result['D'])}
    assert sum(z['n']for z in trace.values())==2016
    assert sig==pins(m)
    tr.check()
    print('verified',put(loc(m),dict(sig=sig,job=os.environ['SLURM_JOB_ID'],prior=previous,rank=ranks()[1],bills=result,asks=trace)))
if __name__=='__main__':
    os.umask(0o077)
    for model in sys.argv[1:]: verify(model)

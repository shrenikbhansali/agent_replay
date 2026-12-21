"""Separate the snapshot accompanying a supervision pair from the candidates that receive supervision."""
import sqlite3,sys,os,collections,functools,json,time,math,tarfile
import pack702 as engine
from pack702 import release,ROOT,Path,hx,put,sha,load
from release701 import get,DS,PLAN,SEED
OUT=ROOT/'results/program/703'
LOCK=engine.OUT/'encoded.json'
CELLS='AMNCGPBZ'
def source(m):
    assert load(release.LOCK)['pins']==release.pins()
    assert load(LOCK)['lock']==sha(release.LOCK)and load(LOCK)['packed']==sha(Path(engine.__file__))
    files=[Path(__file__),Path(engine.__file__),Path(release.__file__),release.DOC,release.LOCK,LOCK,ROOT/'env'/(m+'.json'),
           *[ROOT/'src'/(f+'.py')for f in ('trace499','seal511','schoollm','lmcore','catalogue699','obtain699')]]
    return {str(p.resolve().relative_to(ROOT)):sha(p)for p in files}
@functools.lru_cache(None)
def memory(d,f,s):
    if not s:return []
    return sorted(memory(d,f,s-1)+get(d,f,s,'teach'),key=lambda x:hx([SEED,'keep',x['key']]))[:16]
@functools.lru_cache(None)
def cohort(d,f,s):
    rows=sum([get(d,f,i,'public')for i in range(1,s+1)],[])
    assert all(set(x)=={'q','stage','key'}for x in rows)
    assert len({x['key']for x in rows})==len(rows)
    assert not {x['key']for x in rows}&{x['key']for x in memory(d,f,s)}
    return rows
def sample(d,f,s,rows,n,kind):
    chosen=[]
    if rows:
        for repeat in range(math.ceil(n/len(rows))):
            chosen.extend(sorted(rows,key=lambda x:hx([SEED,'allocation',d,f,s,kind,repeat,x['key']])))
    return chosen[:n]
def steps(d,f,s,v):
    fresh=get(d,f,s,'teach');old=memory(d,f,s-1)
    if not fresh or v in 'BZ':return []
    count=max(6,len(fresh))
    current=sample(d,f,s,fresh,count,'current')
    prior=sample(d,f,s,(fresh if v=='P'else old)if old else [],count,'prior')
    assert all(z['stage']<=s for z in current+prior)
    out=[]
    for ep in range(2):
        b=sorted(range(count),key=lambda j:hx([SEED,'fresh',d,f,s,ep,j]))
        u=sorted(range(count),key=lambda j:hx([SEED,'earlier',d,f,s,ep,j]))
        for i,j in zip(b,u,strict=True):out.append([current[i]]+([prior[j]]if prior else []))
    return out
def context(v,current,original,fit):
    assert v in list(CELLS)
    roster=original if fit and v in 'AMN'else current
    shown=[]if v in 'NGZ'else (original if fit and v=='A'else current)
    return shown,roster
FIELDS=('decisions','tokens','packed','calls','squares')
def prepare(t,d,f,s,v):
    now=get(d,f,s,'menu');schedule=steps(d,f,s,v)
    pairs={};pub={};log={};cost=collections.Counter()
    seen=[]
    for group in schedule:
        for x in group:
            k=x['key'];seen.append(k)
            if k not in pairs:
                then=get(d,f,x['stage'],'menu')
                view,cand=context(v,now,then,True)
                label=[int(o in x['target'])for o in cand]
                assert 0<sum(label)==len(x['target'])<len(cand) and set(cand)<=set(now)
                token=engine.prepare(t,x['q'],view,cand)
                pairs[k]=token,label
                pub[k]=hx([x['q'],view,cand]);log[k]=engine.costs(token)
            cost.update({z:log[k][z]for z in FIELDS})
    groups=[[x['key']for x in g]for g in schedule]
    fee=dict(**{z:cost[z]for z in FIELDS},steps=len(groups),positions=len(seen),replay=sum(x['stage']<s for g in schedule for x in g),
        known=len(memory(d,f,s)),width=len(now),inputs=len(get(d,f,s,'teach')),history=hx(memory(d,f,s)),placement=hx(groups),
        pairs=hx({x['key']:[x['q'],context(v,now,get(d,f,x['stage'],'menu'),True)[1],pairs[x['key']][1]] for g in schedule for x in g}),
        view=hx(pub),tokens_id=hx(pairs))
    return pairs,groups,fee
def questions(t,d,f,s,v):
    current=get(d,f,s,'menu')
    items={};keys={};cost=collections.Counter()
    for x in cohort(d,f,s):
        then=get(d,f,x['stage'],'menu')
        view,cand=context(v,current,then,False)
        assert cand==current
        requests={'current':view}
        if s==len(PLAN[d][0]) and x['stage']<s:
            requests['original']=then if view else []
        for label,roster in requests.items():
            k=x['key'];u=hx([x['q'],roster,cand])
            if u not in items:
                items[u]=engine.prepare(t,x['q'],roster,cand)
                log=engine.costs(items[u])
                cost.update({z:log[z]for z in FIELDS})
            keys.setdefault(k,{})[label]=u
    cost=dict(**{z:cost[z]for z in FIELDS},n=len(keys),prompts=len(items),text=hx(keys),code=hx(items),menu=hx(current))
    return items,keys,cost
def verify_plan(m):
    t=engine.tokenize(m);sig=source(m)
    result=[];digests={}
    for d in DS:
        for f in (0,1):
            for s in range(1,len(PLAN[d][0])+1):
                shared={}
                for v in CELLS:
                    _,_,a=prepare(t,d,f,s,v)
                    if v in 'AMNCG':
                        for k in ('steps','positions','replay','placement','history'):assert shared.setdefault(k,a[k])==a[k]
                    if v in 'AMN':assert shared.setdefault('same',a['pairs'])==a['pairs']
                    if v in 'CG':assert shared.setdefault('all',a['pairs'])==a['pairs']
                    b=bool(v in 'NGZ')
                    if b not in shared:shared[b]=questions(t,d,f,s,v)[-1]
                    digest=hx([a,shared[b]])
                    digests[f'{d}/{f}/{s}/{v}']=digest
                    result.append(dict(d=d,f=f,s=s,v=v,**a,**{'q'+k:z for k,z in shared[b].items()}))
        print('checked',d,len(result),flush=True)
    t.check()
    assert sig==source(m)
    stats={v:{key:sum(z[key]for z in result if z['v']==v)for key in ('steps','positions','replay','decisions','tokens','packed','calls','qn','qdecisions','qtokens','qpacked','qcalls')}for v in CELLS}
    print(stats,flush=True)
    print('frozen',put(OUT/(m+'.json'),dict(code=sig,job=os.environ['SLURM_JOB_ID'],digest=digests,totals=stats,plan=result)))
if __name__=='__main__':
    os.umask(0o077);verify_plan(*sys.argv[1:])


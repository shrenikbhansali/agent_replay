"""Six combinations of exposure and timing on a second task-family order."""
import sqlite3,sys,time,os,functools,math,itertools,collections
import cold648 as cold
import arrive628 as choose
from cold648 import ROOT,Path,hx,put,load,sha,lib,t,panel,data,lang,cur
OUT=ROOT/'results/program/649'
DOC=ROOT/'notes/649_pre.md'
STUDY=10639
STEPS=(24,96)
CHOICES=('M','L','X','V','T','F')
def config(m,base,k):
    a=cold.config(m,'C');a.base=base;a.k=int(k)
    assert a.k in (8,32)and base.isdigit()
    return a
def pins(a):
    s=cold.pins(a)
    for p in (Path(__file__),DOC,Path(choose.__file__)):
        s['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return s
def folder(a,j):return ROOT/'runs'/('_'.join(['timing649',a.m,a.base,str(a.k),j]))
def dest(a):return OUT/a.m/a.base/str(a.k)
def path(d,v):return d/(v+'.safetensors')
def identity(a):
    d,r,key=cold.approved(cold.config(a.m,'C'),a.base);p=cold.path(d,6)
    assert sha(p)==r[6]['weights']
    return p,dict(check=key,file=r[6]['weights'])
@functools.lru_cache(None)
def early():
    rows=cold.prefix();bank=lib.learn(rows[0])
    lessons=[x for b in rows for r in b if(x:=cold.unit(r,bank))]
    assert len(rows)==7 and len(lessons)==343 and len(bank)==3
    return rows,lessons,bank
@functools.lru_cache(None)
def stream(k):
    assert 0<=k<=116
    if not k:return []
    return stream(k-1)+[cold.release('later/'+s+str(k))for s in 'CHR']
@functools.lru_cache(None)
def material(k):
    stages,old,earlybank=early()
    arrive=stream(k)
    catalog=lib.learn(stages[0]+arrive)
    assert len(earlybank)==3 and len(catalog)==(6 if k>=3 else 3)
    for c,x in earlybank.items():assert catalog[c]['steps']==x['steps']
    later=[x for r in arrive if(x:=cold.unit(r,catalog))]
    assert not any(u['call'].split(' | ')[0]in earlybank for u in later)
    if k==8:assert len(later)==24
    if k==32:assert len(later)==94
    current=old+later
    assert len({x['key']for x in current})==len(current)
    return old,later,catalog,current[-96:]
def repeat(xs,n,p):
    return [q for i in range(math.ceil(n/len(xs)))for q in sorted(xs,key=lambda x:hx([STUDY,'draw',p,i,x]))][:n]
def render(k):
    old,new,bank,final=material(k)
    index=old+new
    loc={x['key']:j for j,x in enumerate(index)}
    norm=data.lessons.norm
    texts={};links={}
    for x in old[-96:]+new:
        key=x['key'];where=loc[key]
        assert where>96
        for v,pool in [('M',[]),('L',final),('T',index[where-96:where]),('F',old[-96:])]:
            allowed=[u for u in pool if u['key']!=key and norm(x['q'])!=norm(u['q'])]
            near=choose.rank(x,allowed,'L')if v!='M'else[]
            assert len(near)==3*(v!='M') and all(lib.decode(z['call'],bank)for z in near)
            if v=='T':assert all(loc[z['key']]<where for z in near)
            j=v+key
            texts[j]=(j,cold.message(x,bank,near),x['call'])
            links[j]=[z['key']for z in near]
    return texts,links
def lottery(a):
    old,new,bank,final=material(a.k)
    items,links=render(a.k)
    pools=collections.defaultdict(list)
    for x in new:pools[x['call'].split(' | ')[0]].append(x['key'])
    assert len(pools)==3
    prior=repeat([x['key']for x in old[-96:]],32,'E')
    by=[repeat(pools[c],32,c)for c in sorted(pools)]
    program={};near={x['key']for x in new}
    for n in STEPS:
        past=prior[:n//3]
        fresh=[q for bundle in zip(*by) for q in bundle][:n]
        keys=past+fresh
        assert not near&set(past)and set(fresh)<=near and len(fresh)==n
        for v in CHOICES:
            batches=[];slots=len(keys);shows=lookups=0
            for epoch in range(2):
                mode={'X':'ML','V':'LM'}.get(v,v*2)[epoch]
                seq=[mode+keys[j]for j in sorted(range(slots),key=lambda j:hx([STUDY,'shuffle',epoch,j]))]
                assert len(seq)%8==0
                batches.extend(seq[i:i+8]for i in range(0,slots,8))
                shows+=sum(bool(links[j]) for j in seq)
                lookups+=sum(u in near for j in seq for u in links[j])
            program[v+str(n)]=(batches,dict(slots=slots,earlier=len(past),fresh=n,unique=len(set(fresh)),prior=hx(past),
                selection=hx(keys),shows=shows,seen_later=lookups,repeats=max(collections.Counter(fresh).values())))
    used=sorted({q for batches,_ in program.values()for b in batches for q in b})
    return [items[z]for z in used],program,dict(bank=hx(bank),archive=hx(final),prior=hx(old),later=hx(new),
                selected=hx(links),prompts=hx(items),pools={q:len(items)for q,items in pools.items()},program=hx(program))
def prepare(tr,a):
    examples,program,meta=lottery(a)
    rows=cold.encoded(tr,examples)
    ledger={label:cold.costs(rows,batches,fee)for label,(batches,fee)in program.items()}
    return rows,{v:b for v,(b,f)in program.items()},dict(materials=meta,examples=hx(rows),fees=ledger)
def origin(a,j):
    d=folder(a,j);doc=load(d/'sealed.json')
    assert doc['job']==j and doc['pins']==pins(a)and load(d/'args.json')==vars(a)
    assert doc['source']==identity(a)[1]and doc['audit']==sha(dest(a)/'audit.json')
    assert doc['archive']==sha(d/'source.tar.gz') and doc['traces']==sha(d/'traces.json')and doc['env']==sha(d/'environment.json')
    e=load(d/'environment.json')
    assert e['model']==load(ROOT/'env'/(a.m+'.json'))and e['seed']==a.seed and e['rank']==a.rank and e['target']=='full'
    return d,doc
def access(a,j):
    d,x=origin(a,j);p=dest(a)/j/'checked.json';r=load(p)
    assert r['job']==j and r['receipt']==sha(d/'sealed.json')and x['charges']==r['charges']
    return d,x['charges'],sha(p)
def run(mode,*args):
    tic=time.monotonic();job=os.environ['SLURM_JOB_ID']
    assert mode in ('audit','fit','verify')
    if mode=='verify':j,*args=args
    else:j=job
    a=config(*args);sig=pins(a)
    audit=dest(a)/'audit.json'
    if mode=='audit':
        tr=panel.FixedSize(t.tokenizer(a.m))
        _,_,check=prepare(tr,a);tr.check()
        print('counts',[(k,z['unique'],z['inputs'])for k,z in check['fees'].items()])
        assert sig==pins(a)
        print('verified',put(audit,dict(args=vars(a),pins=sig,job=job,check=check)));return
    base,ref=identity(a);cert=load(audit);charges={}
    if mode=='fit':
        import torch
        from schoollm import save,verify,loadweights
        from lmcore import now
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        d=folder(a,j);d.mkdir(exist_ok=False,parents=True);archive=panel.snapshot(d,sig);put(d/'args.json',vars(a))
        r=t.actor(a.m,d,a.seed,a.lr);tr=r.tok;traces={}
    else:
        d,doc=origin(a,j);traces=load(d/'traces.json');tr=panel.FixedSize(t.tokenizer(a.m))
    rows,plan,check=prepare(tr,a)
    assert cert['pins']==sig and cert['args']==vars(a)and cert['check']==check
    for v,batches in plan.items():
        fee=check['fees'][v];out=path(d,v)
        if mode=='fit':
            r.reset();loadweights(r,base);r.net.eval()
            start=now();err=verify(r,[rows[k]for k in batches[0]])
            trace=t.learn(r,rows,batches,a);after=save(r,out)
            traces[v]=dict(error=err,trace=trace,weight=after,seconds=now()-start)
        z=traces[v];rec=z['trace']
        assert z['error']<.025 and z['weight']==sha(out) and z['seconds']>0
        t.check(a,rows,batches,rec)
        for n,m in (('inp','inputs'),('out','outputs'),('padded','padded')):
            assert sum(x[n]for x in rec)==fee[m]
        charges[v]=dict(start=ref['file'],weights=z['weight'],seconds=z['seconds'],budget=fee)
        print(mode,v,fee['slots'],round(z['seconds'],2),round(time.monotonic()-tic,2),flush=True)
    assert sig==pins(a)and set(traces)==set(charges)==set(plan)
    if mode=='fit':
        print('sealed',put(d/'sealed.json',dict(job=job,pins=sig,source=ref,archive=archive,traces=put(d/'traces.json',traces),
              audit=sha(audit),charges=charges,env=sha(d/'environment.json'),seconds=time.monotonic()-tic)))
    else:
        tr.check();assert doc['charges']==charges
        print('verified',put(dest(a)/j/'checked.json',dict(job=j,validator=job,receipt=sha(d/'sealed.json'),charges=charges)))
        assert access(a,j)[1]==charges
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

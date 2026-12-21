"""Issue program calls on 32 other wordings and 84 distinct plans after each behavior arrives."""
import sqlite3,sys,os,time,functools,collections
import train664 as fit
from train664 import ROOT,Path,hx,sha,put,load,cold,lib,t,panel,data,cur
import arrive628 as choose
from arrive628 import gen,CAP
OUT=ROOT/'results/program/665'
def conf(m,order,*items):
    a=fit.config(m,order,items[0].split(':')[0])
    pairs=dict(x.split(':')for x in items)
    assert 0<len(items)==len(pairs)<=4 and all(x.isdigit()for x in pairs.values())
    for k in pairs:fit.config(m,order,k)
    a.fits=pairs;a.label='_'.join(pairs)
    return a
def pins(a):
    sig=fit.pins(a)
    for p in (Path(__file__),Path(fit.__file__),Path(choose.__file__),Path(choose.grammar.__file__),Path(gen.__file__)):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
def folder(a,j):return ROOT/'runs'/('_'.join(['held665',a.m,a.order,a.label,j]))
def dest(a):return OUT/a.m/a.order/a.label
@functools.lru_cache(None)
def public(order,i):
    q=cur.get(order,i,'public')
    assert len(q)==len({x['case']for x in q})==116
    assert [g['case']for g in fit.released(order,i)]==[x['case']for x in q[:32]]
    return q
def cohort(order,i):
    select=public(order,i)
    if i==5:select=select+sum([public(order,j)[32:]for j in range(i)],[])
    assert len(select)==len({x['case']for x in select})==116+420*(i==5)
    return select
def queries(a):
    messages={};banks={};routes={};used={};metadata={}
    for i in range(6):
        key=str(i)
        bank,mem,_=fit.state(a.order,i)
        items=cohort(a.order,i)
        assert not {g['case']for g in items[32:]}&{x['key']for x in mem}
        banks[key]=bank
        msgs=messages[key]={}
        receipt=routes[key]={};picked=used[key]={}
        for x in items:
            q=dict(key=x['case'],q=x['q'],places=data.scene(x['obs']))
            for option in ('plain','live'):
                near=choose.rank(q,mem,'L')if option=='live'else []
                assert len(near)==3*int(option=='live')
                msg=cold.message(q,bank,near)
                code=hx(msg)
                assert msgs.setdefault(code,msg)==msg
                receipt.setdefault(option,{})[x['case']]=code
                picked.setdefault(option,{})[x['case']]=[v['key']for v in near]
        metadata[key]=dict(requests=hx(items),bank=hx(bank),memory=hx(mem),inputs=hx(msgs),routes=hx(receipt),examples=hx(picked))
    return messages,banks,routes,used,metadata
def source(a):
    models={};charges={};refs={}
    for variant,j in a.fits.items():
        b=fit.config(a.m,a.order,variant)
        d,fees,cert=fit.approved(b,j)
        assert len(fees)==6
        refs[variant]=cert
        for i,bill in enumerate(fees):
            key=variant+str(i);models[key]=fit.path(d,i)
            charges[key]=bill
            if a.choice in a.fits and variant!=a.choice:
                x=charges[a.choice+str(i)]['budget'];y=bill['budget']
                for what in ('inventory','memory','examples'):
                    assert x[what]==y[what]
                if not {a.choice[1],variant[1]}&set('SP'):
                    for f in ('old','sequence','identity','slots','steps'):assert x[f]==y[f]
    return models,dict(receipts=refs,charges=charges)
def origin(a,j):
    d=folder(a,j);z=load(d/'sealed.json')
    assert z['job']==j and z['pins']==pins(a)and load(d/'args.json')==vars(a)
    assert z['code']==sha(d/'source.tar.gz')and z['env']==sha(d/'environment.json')and z['outputs']==sha(d/'outputs.json')
    env=load(d/'environment.json')
    assert env['seed']==a.seed and env['model']==load(ROOT/'env'/(a.m+'.json'))and env['rank']==a.rank and env['target']=='full'
    return d,z
def access(a):
    p=dest(a);q=p/'checked.json';w=load(q)
    d,z=origin(a,w['job'])
    assert sha(d/'sealed.json')==w['receipt']and sha(p/'lines.json')==w['decoded']
    assert z['actors']==source(a)[1] and w['keys']==z['keys']
    return load(p/'lines.json'),w['keys'],sha(q)
def run(mode,*args):
    assert mode in ('ask','verify','check')
    job=os.environ['SLURM_JOB_ID'];tic=time.monotonic()
    if mode=='verify':j,*args=args
    else:j=job
    a=conf(*args);sig=pins(a)
    messages,banks,routes,used,keys=queries(a)
    print('coverage',len(routes),[len(y)for y in messages.values()],flush=True)
    engines={s:choose.Decoder(b)for s,b in banks.items()}
    if mode=='check':
        tr=panel.FixedSize(t.tokenizer(a.m))
        for g,b in banks.items():
            engines[g].init(tr)
            assert all(len(gen.prepare(tr,x))+CAP<=3950 for x in messages[g].values())
        tr.check();print('aligned',hx(keys),flush=True);return
    models,refs=source(a)
    if mode=='ask':
        import torch
        from schoollm import loadweights
        d=folder(a,j);d.mkdir(exist_ok=False,parents=True)
        code=panel.snapshot(d,sig);put(d/'args.json',vars(a))
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(a.m,d,a.seed,a.lr);tr=r.tok
        raw={}
    else:
        d,z=origin(a,j)
        assert z['actors']==refs and z['keys']==keys
        raw=load(d/'outputs.json');tr=panel.FixedSize(t.tokenizer(a.m))
    bills={};lines={}
    for v,model in models.items():
        assert sha(model)==refs['charges'][v]['weights']
        if mode=='ask':
            r.reset();loadweights(r,model);r.net.eval();raw[v]={}
        bills[v]={};lines[v]={}
        for g in [v[-1]]:
            items=messages[g]
            bank=banks[g];engine=engines[g]
            if mode=='ask':raw[v][g]=engine.greedy(r,items,cap=CAP,budget=22528)
            else:
                assert set(raw[v][g])==set(items)
                for u,msg in items.items():
                    x=raw[v][g][u];engine.check(tr,msg,x,CAP)
                    text=gen.decoded(tr,x)
                    assert lib.emit(lib.decode(text,bank))==text
                    assert u not in lines[v]
                    lines[v][u]=dict(text=text,inputs=x['tokens'],outputs=len(x['seq']),digest=x['digest'])
            records=list(raw[v][g].values())
            bills[v][g]=dict(queries=len(records),inputs=sum(x['tokens']for x in records),outputs=sum(len(x['seq'])for x in records),
                      padded=sum(x['padded']for x in records),width=sum(x['decwidth']for x in records))
        assert set(raw[v])=={v[-1]}
        print(mode,v,round(time.monotonic()-tic,1),flush=True)
    assert sig==pins(a)and set(raw)==set(bills)
    if mode=='ask':
        print('sealed',put(d/'sealed.json',dict(job=j,pins=sig,code=code,env=sha(d/'environment.json'),
            actors=refs,keys=keys,bills=bills,outputs=put(d/'outputs.json',raw),seconds=time.monotonic()-tic)))
    else:
        tr.check();p=dest(a);p.mkdir(exist_ok=False,parents=True)
        assert bills==z['bills']and all(set(o)=={k for r in routes[v[-1]].values()for k in r.values()}for v,o in lines.items())
        print('verified',put(p/'checked.json',dict(job=j,validator=job,keys=keys,receipt=sha(d/'sealed.json'),
            decoded=put(p/'lines.json',lines),seconds=time.monotonic()-tic)))
        assert access(a)[0]==lines
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

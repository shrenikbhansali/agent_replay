"""Repeated development calls after the update. No metadata or execution feedback."""
import sqlite3,sys,os,time,collections
import replay639 as fit
import arrive628 as choose
from arrive628 import ROOT,Path,hx,sha,put,load,cold,lib,t,panel,gen,CAP
OUT=ROOT/'results/program/640'
def conf(job,*args):
    a=fit.config(*args)
    assert job.isdigit();a.fitted=job
    return a
def pins(a):
    sig=fit.pins(a)
    for p in (Path(__file__),Path(fit.__file__),Path(choose.__file__),ROOT/'src/play626.py'):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
def folder(a,j):return ROOT/'runs'/('_'.join(['apply640',a.m,a.fitted,j]))
def dest(a):return OUT/a.m/a.fitted
def queries(a):
    conds=[(a.k,'J',v)for v in '0LU']+[(a.k,'E','0')]
    if a.k==8:conds.append((32,'J','L'))
    return choose.queries(conds)
def source(a):
    b=fit.config(a.m,a.base,a.k,a.series)
    d,charges,cert=fit.access(b,a.fitted)
    labels=[v+str(n)for n in fit.STEPS for v in fit.CHOICES[a.series]]
    assert set(labels)==set(charges)
    return {v:fit.path(d,v)for v in labels},dict(cert=cert,charges=charges)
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
        for g,items in messages.items():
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
        assert set(raw[v])==set(messages)
        print(mode,v,round(time.monotonic()-tic,1),flush=True)
    assert sig==pins(a)and set(raw)==set(bills)
    if mode=='ask':
        print('sealed',put(d/'sealed.json',dict(job=j,pins=sig,code=code,env=sha(d/'environment.json'),
            actors=refs,keys=keys,bills=bills,outputs=put(d/'outputs.json',raw),seconds=time.monotonic()-tic)))
    else:
        tr.check();p=dest(a);p.mkdir(exist_ok=False,parents=True)
        assert bills==z['bills']and all(set(o)=={k for r in routes.values()for k in r.values()}for o in lines.values())
        print('verified',put(p/'checked.json',dict(job=j,validator=job,keys=keys,receipt=sha(d/'sealed.json'),
            decoded=put(p/'lines.json',lines),seconds=time.monotonic()-tic)))
        assert access(a)[0]==lines
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

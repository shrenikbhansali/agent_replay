"""Replay over an earlier and a later skill archive, with the earlier and later inventories fixed."""
import sqlite3,sys,os,time,collections,functools
import timing649 as fit
import arrive628 as choose
from timing649 import ROOT,Path,hx,sha,put,load,cold,lib,t,panel,data,cur
from arrive628 import gen,CAP
OUT=ROOT/'results/program/650'
def conf(job,*args):
    a=fit.config(*args)
    assert job.isdigit();a.fitted=job
    return a
def pins(a):
    sig=fit.pins(a)
    for p in (Path(__file__),Path(fit.__file__),Path(choose.__file__),Path(choose.grammar.__file__),Path(gen.__file__),
              ROOT/'src/play626.py'):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
def folder(a,j):return ROOT/'runs'/('_'.join(['deploy650',a.m,a.fitted,j]))
def dest(a):return OUT/a.m/a.fitted
@functools.lru_cache(None)
def public():
    z=cold.release('questions')
    assert len(z)==len({x['case']for x in z})==120
    return [dict(key=x['case'],q=x['q'],places=data.scene(x['obs']))for x in z]
@functools.lru_cache(None)
def history(k):
    old,new,bank,mem=fit.material(k)
    if k:
        assert len(bank)==6 and all(bank[key]['steps']==val['steps']for key,val in fit.material(8)[2].items())
    assert len(mem)==96 and not {q['key']for q in public()}&{m['key']for m in mem}
    return bank,mem
def queries(a):
    B=history(8)[0]
    jobs=[('old',history(0)[0],None),('plain',B,None),('before',B,0),('eight',B,8),('later',B,32)]
    prompts={};banks={};routes={};used={};info={}
    for arm,bank,k in jobs:
        sig=hx(sorted(bank))
        banks[sig]=bank
        msgs=prompts.setdefault(sig,{})
        labels=routes[arm]={};meta=used[arm]={}
        mem=history(k)[1]if k is not None else []
        for q in public():
            near=choose.rank(q,mem,'L')if mem else []
            assert len(near)==(3 if mem else 0) and all(lib.decode(z['call'],bank)for z in near)
            text=cold.message(q,bank,near)
            code=hx(text)
            assert msgs.setdefault(code,text)==text
            labels[q['key']]=code;meta[q['key']]=[e['key']for e in near]
        info[arm]=dict(installed=sig,bank=hx(bank),k=k,archive=hx(mem),selection=hx(meta),entries=hx(labels))
    return prompts,banks,routes,used,dict(arms=info,inference=hx(prompts),public=hx(public()))
def source(a):
    b=fit.config(a.m,a.base,str(a.k))
    d,charges,cert=fit.access(b,a.fitted)
    labels=[v+str(n)for n in fit.STEPS for v in fit.CHOICES]
    assert set(labels)==set(charges)
    base,proof=fit.identity(b)
    models={'N':base,**{v:fit.path(d,v)for v in labels}}
    charges=dict(N=dict(weights=proof['file']),**charges)
    return models,dict(cert=cert,charges=charges,origin=proof)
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

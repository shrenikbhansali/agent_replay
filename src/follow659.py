"""Use each checkpoint only on its immediately following block."""
import windows655 as win
import sqlite3,sys,os,time,collections,functools
import replay639 as fit
import arrive628 as choose
from replay639 import ROOT,Path,hx,sha,put,load,cold,lib,t,panel,data
cur=cold.cur
CHOICES='MLX'
from arrive628 import gen,CAP
OUT=ROOT/'results/program/659'
def conf(at,job,*args):
    a=fit.config(*args)
    assert job.isdigit();a.fitted=job
    a.at=int(at)
    assert a.at in (8,32,64,96)and a.k==min(32,a.at)
    return a
def pins(a):
    sig=fit.pins(a)
    for p in (Path(__file__),Path(fit.__file__),Path(choose.__file__),Path(choose.grammar.__file__),Path(gen.__file__),
              ROOT/'src/play626.py'):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    sig['files'].update(win.pin())
    sig['files'][str(win.LOCK.relative_to(ROOT))]=sha(win.LOCK)
    return sig
def folder(a,j):return ROOT/'runs'/('_'.join(['follow659',a.m,a.fitted,str(a.at),j]))
def dest(a):return OUT/a.m/a.fitted/str(a.at)
@functools.lru_cache(None)
def public(at):
    return [dict(key=x['case'],q=x['q'],places=data.scene(x['obs']))for x in win.window('four',at)]
@functools.lru_cache(None)
def history(k):
    earlier=choose.earlier()
    posts=choose.stream(k)
    bank=lib.learn(earlier[0]+posts)
    mem=[x for g in sum(earlier,[])+posts if(x:=cold.unit(g,bank))][-96:]
    if k<=32:
        _,_,buf,_,book,_=fit.diag.examples(k)
        assert buf==mem and book==bank
    assert len(bank)==6 and len(mem)==96
    return bank,mem
def queries(a):
    B=history(a.at)[0]
    jobs=[('plain',B,None),('live',B,a.at)]
    if a.at==32:jobs.append(('lag',B,8))
    if a.at>32:jobs.append(('frozen',B,32))
    trainkeys={r['case']for r in sum(choose.earlier(),[])+choose.stream(a.at)}
    assert not trainkeys&{r['key']for r in public(a.at)}
    assert all(history(i)[0][s]['steps']==B[s]['steps']for i in {a.k,8}for s in B)
    prompts={};banks={};routes={};used={};info={}
    for arm,bank,k in jobs:
        sig=hx(sorted(bank))
        banks[sig]=bank
        msgs=prompts.setdefault(sig,{})
        labels=routes[arm]={};meta=used[arm]={}
        mem=history(k)[1]if k is not None else []
        assert all(x["key"]in trainkeys for x in mem)
        for q in public(a.at):
            near=choose.rank(q,mem,'L')if mem else []
            assert len(near)==(3 if mem else 0) and all(lib.decode(z['call'],bank)for z in near)
            text=cold.message(q,bank,near)
            code=hx(text)
            assert msgs.setdefault(code,text)==text
            labels[q['key']]=code;meta[q['key']]=[e['key']for e in near]
        info[arm]=dict(installed=sig,bank=hx(bank),k=k,archive=hx(mem),selection=hx(meta),entries=hx(labels))
    return prompts,banks,routes,used,dict(arms=info,inference=hx(prompts),public=hx(public(a.at)))
def source(a):
    b=fit.config(a.m,a.base,str(a.k),a.series)
    d,charges,cert=fit.access(b,a.fitted)
    labels=[v+str(n)for n in fit.STEPS for v in CHOICES]
    assert set(labels)<set(charges) and a.series=='basic'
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

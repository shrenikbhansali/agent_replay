"""A prompt intervention at fixed terminal weights and a common six-procedure output grammar."""
import sqlite3,sys,os,collections,itertools,time,functools
import held665 as held
from held665 import ROOT,Path,hx,sha,put,load,cold,lib,data,t,panel,fit,choose,gen,CAP
OUT=ROOT/'results/program/683'
DOC=ROOT/'notes/683_pre.md'
def config(*args):
    a=held.conf(*args)
    assert all(k in ('VM','VA','VP','VL','VT','VX','VS')for k in a.fits)
    return a
def dest(a):return OUT/a.m/a.order/a.label
def folder(a,j):return ROOT/'runs'/('_'.join(['show683',a.m,a.order,a.label,j]))
def pins(a):
    sig=held.pins(a)
    for p in (DOC,Path(__file__),Path(held.__file__)):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
def assets(a):
    sources={};weights={}
    for name,j in a.fits.items():
        path,bills,proof=fit.approved(fit.config(a.m,a.order,name),j)
        weights[name]=fit.path(path,5)
        assert len(bills)==6 and bills[5]['weights']==sha(weights[name])
        sources[name]=dict(receipt=proof,weights=sha(weights[name]))
    return weights,sources
@functools.lru_cache(None)
def conditions(order):
    seq=[];states={}
    for i in range(6):
        bank=fit.state(order,i)[0]
        [new]=set(bank)-set(seq);seq.append(new)
        assert set(seq)==set(bank)
        states['v'+str(i+1)]=sorted(bank)
    names=sorted(bank)
    for i,k in enumerate(seq):
        states['omit'+str(i+1)]=[x for x in names if x!=k]
    assert states['v5']==states['omit6']
    states['reverse']=names[::-1]
    states['first']=[seq[-1]]+states['v5']
    states['last']=states['v5']+[seq[-1]]
    return seq,states,bank
def questions(order):
    tests=sum([held.public(order,i)[32:]for i in range(6)],[])
    assert len(tests)==len({x['case']for x in tests})==504
    seq,menus,bank=conditions(order)
    msgs={};routes={}
    for q in tests:
        key=q['case'];qpub=dict(key=key,q=q['q'],places=data.scene(q['obs']))
        original=cold.message(qpub,bank,[])
        at='\nAvailable routines:\n';end='\nPublic game names: '
        l,m,r=original.partition(at);prev,s,right=r.partition(end)
        assert m==at and s==end and prev=='\n'.join(sorted(bank))
        answers=routes[key]={}
        for u,shown in menus.items():
            prompt=l+m+'\n'.join(shown)+s+right
            if shown==sorted(shown):assert prompt==cold.message(qpub,{v:bank[v]for v in shown},[])
            k=hx(prompt);answers[u]=k
            assert msgs.setdefault(k,prompt)==prompt
    assert all(len(r)==15 and r['v5']==r['omit6']for r in routes.values())
    return seq,bank,msgs,routes,dict(sequence=seq,menus=menus,inventory=hx(bank),text=hx(msgs),keys=hx(routes),
          tests=hx(tests),distinct=len(msgs))
def origin(a,j):
    d=folder(a,j);z=load(d/'sealed.json')
    assert z['job']==j and z['pins']==pins(a)and load(d/'args.json')==vars(a)
    assert z['code']==sha(d/'source.tar.gz')and z['env']==sha(d/'environment.json')and z['outputs']==sha(d/'outputs.json')
    env=load(d/'environment.json')
    assert env['seed']==a.seed and env['model']==load(ROOT/'env'/(a.m+'.json'))and env['rank']==a.rank and env['target']=='full'
    assert z['sources']==assets(a)[1]
    return d,z
def access(a):
    p=dest(a);proof=p/'checked.json';check=load(proof)
    d,z=origin(a,check['job'])
    assert check['receipt']==sha(d/'sealed.json')and check['data']==sha(p/'responses.json')
    seq,bank,msgs,routes,meta=questions(a.order);assert z['meta']==meta==check['meta']
    return load(p/'responses.json'),seq,bank,routes,sha(proof)
def run(mode,*args):
    tic=time.monotonic();job=os.environ['SLURM_JOB_ID']
    assert mode in ('ask','verify')
    if mode=='ask':j=job
    else:j,*args=args
    a=config(*args);sig=pins(a)
    seq,bank,msgs,routes,meta=questions(a.order)
    print(mode,j,seq,len(msgs),flush=True)
    engine=choose.Decoder(bank)
    if mode=='ask':
        import torch
        from schoollm import loadweights
        models,sources=assets(a)
        d=folder(a,j);d.mkdir(exist_ok=False,parents=True)
        code=panel.snapshot(d,sig);put(d/'args.json',vars(a))
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(a.m,d,a.seed,a.lr);tr=r.tok;raw={}
    else:
        d,z=origin(a,j)
        assert z['meta']==meta
        raw=load(d/'outputs.json');tr=panel.FixedSize(t.tokenizer(a.m))
    bills={};lines={}
    for v in a.fits:
        if mode=='ask':
            r.reset();loadweights(r,models[v]);r.net.eval()
            raw[v]={}
            keys=list(msgs)
            for i in range(0,len(keys),1008):
                batch={k:msgs[k]for k in keys[i:i+1008]}
                raw[v].update(engine.greedy(r,batch,cap=CAP,budget=22528))
                print(v,len(raw[v]),round(time.monotonic()-tic,2),flush=True)
        else:
            lines[v]={}
            for k,msg in msgs.items():
                x=raw[v][k]
                engine.check(tr,msg,x,CAP);text=gen.decoded(tr,x)
                assert lib.emit(lib.decode(text,bank))==text
                lines[v][k]=dict(text=text,inputs=x['tokens'],outputs=len(x['seq']),digest=x['digest'])
        assert set(raw[v])==set(msgs)
        values=list(raw[v].values())
        bills[v]=dict(n=len(values),inputs=sum(x['tokens']for x in values),outputs=sum(len(x['seq'])for x in values),
            width=sum(x['decwidth']for x in values),padded=sum(x['padded']for x in values))
        print(mode,v,bills[v],round(time.monotonic()-tic,1),flush=True)
    assert sig==pins(a)
    if mode=='ask':
        print('sealed',put(d/'sealed.json',dict(job=j,pins=sig,code=code,env=sha(d/'environment.json'),sources=sources,
            meta=meta,bills=bills,outputs=put(d/'outputs.json',raw),seconds=time.monotonic()-tic)))
    else:
        tr.check();assert bills==z['bills']
        p=dest(a);p.mkdir(exist_ok=False,parents=True)
        print('verified',put(p/'checked.json',dict(job=j,grade=job,receipt=sha(d/'sealed.json'),args=vars(a),meta=meta,
                 data=put(p/'responses.json',lines),seconds=time.monotonic()-tic)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

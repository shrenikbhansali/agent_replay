"""Sequential behavior cloning on two presentations per state. One checkpoint before branching."""
import sqlite3,sys,os,time,tarfile,math
import support886 as render
from support886 import ROOT,Path,hx,sha,load,put,actor,training,learn,core,env,cfg,DOM,ORDERS,ARMS
OUT=ROOT/'results/program/887'
def dest(a):return OUT/a.m/a.o/a.v
def path(a,j):return ROOT/'runs'/('_'.join(('adapt887',a.m,a.o,a.v,j)))
def weights(d,i):return d/('round'+str(i)+'.safetensors')
def snapshot(d,sig):
    path=d/'source.tar.gz'
    with tarfile.open(path,'x:gz',compresslevel=2)as z:
        for name,q in sig['files'].items():
            p=ROOT/name
            assert sha(p)==q
            if p.suffix in ('.py','.md'):z.add(p,arcname=name,recursive=False)
    return sha(path)
def platform(d,a):
    m=load(d/'environment.json')
    assert m['model']==load(ROOT/'env'/(a.m+'.json'))and m['seed']==a.seed
    assert m['rank']==8 and m['target']=='full'and 'H100'in m['gpu']
    return m['gpu']
def start(m,o,v):
    return 0 if v=='R'else 1
def signature(a):
    assert load(render.file(a.m))['sig']==render.pins(a.m)
    pins=render.pins(a.m)
    for f in (render.file(a.m),Path(__file__).resolve(),ROOT/'src/seal511.py'):
        pins[str(f.relative_to(ROOT))]=sha(f)
    d=prev=None
    if a.v!='R':
        prev=access(cfg(a.m,a.o,'R'),0)
        d=prev[0];prev=dict(hash=prev[1],check=prev[2])
    return dict(files=pins,prior=prev),d
def origin(a,j,sig):
    p=path(a,j);r=load(p/'sealed.json')
    assert r['job']==j and r['args']==vars(a)and r['sig']==sig
    assert r['src']==sha(p/'source.tar.gz')and r['env']==sha(p/'environment.json')and r['gpu']==platform(p,a)
    assert r['fit']==sha(p/'trace.json')
    first=start(a.m,a.o,a.v)
    for i in range(first,3):
        assert r['adapters'][str(i)]==sha(weights(p,i))
    return p,r
def access(a,i=2):
    p=dest(a)/'checked.json';q=load(p)
    d,z=origin(a,q['gpu'],signature(a)[0])
    assert q['log']==sha(d/'sealed.json')and q['adapters']==z['adapters']
    return weights(d,i),z['adapters'][str(i)],sha(p)
def restore(r,p):
    import torch
    from safetensors.torch import load_file
    r.reset();r.net.eval()
    if p is None:
        assert all(torch.equal(w,z)for w,z in zip(r.params,r.initial,strict=True))
    else:
        core.loadweights(r,p)
        expected=load_file(str(p),device='cpu')
        assert len(expected)==len(r.params)
        for k,w in r.net.named_parameters():
            if w.requires_grad:
                assert w.grad is None and torch.equal(w.detach().cpu(),expected.pop(k))
        assert not expected
    assert not r.opt.state and not getattr(r.net.config,'attention_dropout',0.)
    assert not any(isinstance(v,torch.nn.modules.dropout._DropoutNd)and v.p for v in r.net.modules())
def run(m,o,v,j=None):
    begin=time.monotonic();slurm=os.environ['SLURM_JOB_ID'];fitting=j is None
    a=cfg(m,o,v);sig,initial=signature(a)
    first=start(m,o,v)
    if fitting:
        import torch
        j=slurm;d=path(a,j);d.mkdir(exist_ok=False,parents=True)
        code=snapshot(d,sig)
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=actor(m,d,a.seed,a.lr);restore(r,initial)
        gpu=platform(d,a);fits={};adapters={}
    else:
        d,sealed=origin(a,j,sig)
        fits=load(d/'trace.json');adapters=sealed['adapters']
        assert len(fits)==len(adapters)==3-first
    data,meta,proof=render.public(m,o)
    course,fees=render.trial(o,v,meta,data)
    assert fees==proof['fees'][o+v]
    assert fees[0]==proof['fees'][o+'R'][0]and sum(b['steps']for b in fees)==320
    for i in range(first,3):
        steps=course[i];b=fees[i];stage=str(i)
        present=set(DOM[s]for s in o[:i+1])
        subset={k:t for k,t in data.items()if k.split('/')[0]in present}
        assert all(q in subset for g in steps for q in g)
        if fitting:
            r.net.eval()
            err=core.verify(r,[subset[k]for k in steps[0]])
            trace=learn.learn(r,subset,steps,a)
            adapters[stage]=core.save(r,weights(d,i))
            fits[stage]=dict(rows=trace,error=err)
        else:
            trace=fits[stage]['rows'];err=fits[stage]['error']
        assert err<.025
        training.check(a,subset,steps,trace)
        for k in ('inp','out','n','padded'):assert sum(x[k]for x in trace)==b[k]
        if i:assert adapters[stage]!=(sig['prior']['hash']if i==first else adapters[str(i-1)])
        print('trained'if fitting else'checked',m,o,v,i,len(trace),b['padded'],round(time.monotonic()-begin,2),flush=True)
    assert sig==signature(a)[0]
    if fitting:
        print('sealed',put(d/'sealed.json',dict(sig=sig,args=vars(a),job=j,src=code,env=sha(d/'environment.json'),
              gpu=gpu,fit=put(d/'trace.json',fits),adapters=adapters,bills=fees,peak=torch.cuda.max_memory_allocated(),
              seconds=time.monotonic()-begin)),flush=True)
    else:
        assert fees==sealed['bills']
        p=dest(a);p.mkdir(parents=True,exist_ok=False)
        serial=put(p/'checked.json',dict(gpu=j,cpu=slurm,log=sha(d/'sealed.json'),adapters=adapters))
        assert access(a)[2]==serial
        print('verified',m,o,v,serial,flush=True)
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])

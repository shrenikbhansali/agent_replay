"""Matched updates with identical starting parameters and no outcome feedback."""
import sqlite3,os,sys,time,math
import local845 as sweep
from local845 import ROOT,Path,hx,sha,put,load,panel,t,gen,src,prior,config,parts,sign_order
OUT=ROOT/'results/program/846'
def folder(m,q,j):return ROOT/'runs'/('_'.join(('one846',m,q,j)))
def dest(m,q):return OUT/m/q
def identity(m):
    s,tag=sweep.read(m)
    return s,dict(files={**s['sig']['files'],'src/one846.py':sha(Path(__file__)),
             str(sweep.path(m).relative_to(ROOT)):tag},checkpoint=s['sig']['parent'],sweep=tag)
def names(q):return [g+w for g in parts(q)for w in sign_order(g)]
def environment(d,m):
    meta=load(d/'environment.json')
    assert meta['model']==load(ROOT/'env'/(m+'.json'))and meta['seed']==config(m).seed and meta['rank']==8 and meta['target']=='full'
    assert any(x in meta['gpu']for x in ('H100','H200'))
    return meta['gpu']
def origin(m,q,j,sig):
    d=folder(m,q,j);s=load(d/'sealed.json')
    assert s['job']==j and s['model']==m and s['group']==q and s['pins']==sig and s['order']==names(q)
    assert s['src']==sha(d/'source.tar.gz')and s['env']==sha(d/'environment.json')and s['device']==environment(d,m)
    for k in names(q):
        r=s['variants'][k]
        assert r['adapter']==sha(d/(k+'.safetensors')) and r['log']==sha(d/(k+'.json'))
    return d,s
def access(m,q,sig):
    p=dest(m,q);r=load(p/'checked.json')
    d,s=origin(m,q,r['job'],sig)
    assert r['run']==sha(d/'sealed.json')and r['calls']==sha(p/'calls.json')
    return load(p/'calls.json'),s,sha(p/'checked.json')
def decode(tr,msg,x,cap):
    ans=gen.check(tr,msg,x,cap)
    assert x['padded']+cap<=3950
    stop=x['seq'][-1]==tr.eos_token_id
    text=tr.decode(x['seq'][:-1]if stop else x['seq'],skip_special_tokens=False,clean_up_tokenization_spaces=False)
    return dict(text=text,stopped=stop,special=text!=ans,inputs=x['tokens'],outputs=len(x['seq']),digest=x['digest'],pred=hx(x['seq']))
def match(r,checkpoint):
    import torch
    from schoollm import loadweights
    from safetensors.torch import load_file
    r.reset();r.net.eval();loadweights(r,checkpoint)
    states=load_file(str(checkpoint),device='cpu')
    assert len(states)==len(r.params) and not r.opt.state
    for k,v in r.net.named_parameters():
        if v.requires_grad:
            assert v.grad is None and torch.equal(v.detach().cpu(),states.pop(k))
    assert not states
    assert not any(isinstance(v,torch.nn.modules.dropout._DropoutNd)and v.p for v in r.net.modules())
    assert not getattr(r.net.config,'attention_dropout',0.)
def run(m,q,j=None):
    tick=time.monotonic();job=os.environ['SLURM_JOB_ID']
    a=config(m);s,sig=identity(m)
    start=ROOT/sig['checkpoint']['path'];assert sha(start)==sig['checkpoint']['digest']
    arms=names(q);train=j is None
    if train:
        import torch
        from schoollm import save,verify
        j=job;d=folder(m,q,j);d.mkdir(parents=True,exist_ok=False)
        code=panel.snapshot(d,sig)
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(m,d,a.seed,a.lr);tr=r.tok
        device=environment(d,m);print('starting',m,q,arms,device,flush=True)
    else:
        d,meta=origin(m,q,j,sig);tr=panel.FixedSize(t.tokenizer(m))
    index,table=src.cache(tr,3);sweep.check_table(table,index)
    msgs,routes=src.questions(a,3)
    obs=s['inspection']
    assert hx(msgs)==obs['data'] and hx(routes)==obs['index']
    expenses={};calls={}
    for g in parts(q):
        obj=sweep.both(table,index,g)
        for w in sign_order(g):
            k=g+w;steps,bill=obj[w]
            assert bill==s['plans'][g][w]
            if train:
                match(r,start)
                error=verify(r,[table[v]for v in steps[0]])
                trace=t.learn(r,table,steps,a)
                r.net.eval()
                digest=save(r,d/(k+'.safetensors'))
                print('updated',k,bill['totals']['focal'],round(time.monotonic()-tick,2),flush=True)
                values=gen.greedy(r,msgs,cap=a.cap,budget=32768)
                log=put(d/(k+'.json'),dict(test=error,trace=trace,outputs=values))
            else:
                result=load(d/(k+'.json'));trace=result['trace'];error=result['test']
                digest=sha(d/(k+'.safetensors'));log=sha(d/(k+'.json'));values=result['outputs']
                calls[k]={u:decode(tr,msg,values[u],a.cap)for u,msg in msgs.items()}
            assert error<.025
            t.check(a,table,steps,trace)
            for key in ('inp','out','n','padded'):
                assert sum(b[key]for b in trace)==bill['totals'][key]
            counts=prior.prior.totals(msgs,routes,values)
            assert {u:counts[u]for u in obs if u!='maxin'}=={u:v for u,v in obs.items()if u!='maxin'}
            expenses[k]=dict(adapter=digest,log=log,serve=counts,learn=bill['totals'])
            print('train'if train else 'verify',m,q,k,len(values),counts['outputs'],round(time.monotonic()-tick,2),flush=True)
    assert sig==identity(m)[1] and list(expenses)==arms and sha(start)==sig['checkpoint']['digest']
    if train:
        print('sealed',put(d/'sealed.json',dict(job=j,model=m,group=q,pins=sig,src=code,order=arms,device=device,
             env=sha(d/'environment.json'),variants=expenses,elapsed=time.monotonic()-tick)),flush=True)
    else:
        assert expenses==meta['variants']
        tr.check();p=dest(m,q);p.mkdir(parents=True,exist_ok=False)
        payload=dict(routes=routes,variants=calls)
        print('verified',put(p/'checked.json',dict(job=j,verifier=job,run=sha(d/'sealed.json'),
                  calls=put(p/'calls.json',payload),elapsed=time.monotonic()-tick)),flush=True)
        assert payload==access(m,q,sig)[0]
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])


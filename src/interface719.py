"""Dispatch alternative lists to the same trained adapter. Never reads assessment references."""
import sqlite3,os,sys,math,time,collections,functools
import roster718 as src
from roster718 import ROOT,Path,hx,put,sha,load,gen,t,panel
OUT=ROOT/'results/program/719'
def config(m,ds,o,v):
    assert v in ('A','M','N')
    trainer,n,total=src.spec(ds,o)
    p=src.loc(m,ds,o);before=load(p)
    ref,weights,fit=src.reference(m,ds,o,v)
    assert ref==before['reference'][v]and sha(weights)==ref['sha']
    assert src.pins(m,ds,o)==before['pins']
    return dict(m=m,ds=ds,o=o,v=v,seed=fit.seed,cap=fit.cap,lr=fit.lr,n=total,layers=n,
                source=ref,weights=str(weights.relative_to(ROOT)),check=sha(p))
def stamp(a):
    p=src.loc(a['m'],a['ds'],a['o'])
    assert sha(p)==a['check']
    sig=src.pins(a['m'],a['ds'],a['o'])
    for x in (Path(__file__),p):sig['files'][str(x.resolve().relative_to(ROOT))]=sha(x)
    return sig
def folder(a,j):
    return ROOT/'runs'/('_'.join(['access719',a['m'],a['ds'],a['o'],a['v'],j]))
def dest(a):return OUT/a['m']/a['ds']/a['o']/a['v']
def sealed(a,j):
    d=folder(a,j);z=load(d/'sealed.json')
    assert z['job']==j and z['config']==a and z['sig']==stamp(a)
    assert z['code']==sha(d/'source.tar.gz')and z['env']==sha(d/'environment.json')and z['output']==sha(d/'generations.json')
    meta=load(d/'environment.json')
    assert meta['model']==load(ROOT/'env'/(a['m']+'.json'))and meta['seed']==a['seed']and meta['target']=='full'and meta['rank']==8
    return d,z
def access(a):
    d=dest(a);p=d/'verified.json';z=load(p)
    srcdir,log=sealed(a,z['job'])
    assert z['sealed']==sha(srcdir/'sealed.json')and z['generations']==sha(d/'decoded.json')and z['config']==a
    return load(d/'decoded.json'),sha(p),log
def statistics(msgs,links,data):
    assert set(data)==set(msgs)=={k for row in links.values()for k in row['tags'].values()}
    return dict(prompts=hx(msgs),routes=hx(links),tokens=hx({k:u['tokens']for k,u in data.items()}),distinct=len(data),
        inputs=sum(x['tokens']for x in data.values()),outputs=sum(len(x['seq'])for x in data.values()),
        padded=sum(x['padded']for x in data.values()),width=sum(x['decwidth']for x in data.values()))
def run(mode,*args):
    start=time.monotonic();job=os.environ['SLURM_JOB_ID']
    assert mode in ('ask','verify')
    if mode=='verify':j,*args=args
    else:j=job
    m,ds,o,v=args
    a=config(*args);sig=stamp(a)
    proof=load(src.loc(m,ds,o))
    msgs,links,fee=src.material(ds,o)
    assert proof['material']==fee and len(msgs)==fee['distinct']
    if mode=='ask':
        import torch
        from schoollm import loadweights
        d=folder(a,j);d.mkdir(exist_ok=False,parents=True)
        code=panel.snapshot(d,sig)
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(m,d,a['seed'],a['lr']);weights=ROOT/a['weights']
        loadweights(r,weights);r.net.eval()
        assert sha(weights)==a['source']['sha']
        print('starting',m,ds,o,v,fee['distinct'],fee['positions'],proof['n'],flush=True)
        outputs=gen.greedy(r,msgs,cap=a['cap'],budget=32768 if m=='olmo7'else 45056)
    else:
        d,z=sealed(a,j)
        outputs=load(d/'generations.json')
    cost=statistics(msgs,links,outputs)
    assert cost['tokens']==proof['width']and cost['inputs']==proof['n']
    assert stamp(a)==sig
    if mode=='ask':
        print('sealed',put(d/'sealed.json',dict(job=j,config=a,sig=sig,env=sha(d/'environment.json'),
           code=code,bill=cost,output=put(d/'generations.json',outputs),elapsed=time.monotonic()-start)))
    else:
        assert cost==z['bill']
        tok=panel.FixedSize(t.tokenizer(m))
        decoded={}
        for key,text in msgs.items():
            x=outputs[key];ans=gen.check(tok,text,x,a['cap'])
            assert x['padded']+a['cap']<=3950
            end=x['seq'][-1]==tok.eos_token_id
            raw=x['seq'][:-1]if end else x['seq']
            body=tok.decode(raw,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            decoded[key]=dict(text=body,stopped=end,special=ans!=body,inputs=x['tokens'],outputs=len(x['seq']),digest=x['digest'])
        tok.check()
        for name,y in proof['tokens'].items():
            assert sum(decoded[r['tags'][name]]['inputs']for r in links.values())==y
        f=dest(a);f.mkdir(exist_ok=False,parents=True)
        print('verified',put(f/'verified.json',dict(job=j,validator=job,config=a,sealed=sha(d/'sealed.json'),
           generations=put(f/'decoded.json',decoded),elapsed=time.monotonic()-start)))
        assert access(a)[0]==decoded
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])

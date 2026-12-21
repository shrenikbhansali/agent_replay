"""Serve the 64-record plans without access to a reference action, stage or group."""
import sqlite3,os,sys,time,functools
import project812 as study
from project812 import ROOT,Path,hx,sha,put,load,plan,orig,t,panel,gen,PAIRS,controls,base,design,AGENTS,FITS,POLICIES,config
OUT=ROOT/'results/program/813'
def dest(a):return OUT/a.m/a.agent
def folder(a,j):return ROOT/'runs'/('_'.join(('serve813',a.m,a.agent,j)))
def pins(a):
    sig=study.pins(a.m);path=study.loc(a.m)
    proof=load(path)
    assert proof['sig']==sig and proof['policy']==plan.read()[2]
    for p in (path,Path(__file__),Path(study.__file__)):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
@functools.lru_cache(None)
def obtain(m,p):
    if p in FITS:
        a=design.config(m,p)
        _,z,_,receipt=controls.access(a)
        origin=controls.runfolder(a,z['job'])
        w=z['weights'][-1]
        bills=z['bills']
    else:
        b=config(m,p)
        a=orig.config(m,'0',b.policy)
        _,z,receipt=base.access(a)
        origin=base.folder(a,z['job'])
        w=z['adapters'][-1]
        bills=[x['train']for x in z['bills']]
        if p in AGENTS:assert receipt==load(design.loc(m))['prior'][p]
    f=base.path(origin,3)
    assert sha(f)==w and sum(x['steps']for x in bills)==264
    return f,dict(job=z['job'],receipt=receipt,weight=w,bills=bills,device=load(origin/'environment.json')['gpu'])
def origin(a,j):
    d=folder(a,j);s=load(d/'sealed.json')
    assert s['job']==j and s['configuration']==vars(a)and s['pins']==pins(a)
    assert s['env']==sha(d/'environment.json')and s['code']==sha(d/'source.tar.gz')
    env=load(d/'environment.json')
    assert env['model']==load(ROOT/'env'/(a.m+'.json'))and env['seed']==a.seed and env['rank']==a.rank==8 and env['target']=='full'
    assert s['out']==sha(d/'traces.json')and s['parent']==obtain(a.m,a.agent)[1]
    return d,s
def access(a):
    p=dest(a);r=load(p/'checked.json');d,s=origin(a,r['job'])
    assert r['digest']==sha(d/'sealed.json')and r['calls']==sha(p/'calls.json')
    return load(p/'calls.json'),s,r,sha(p/'checked.json')
def prepare(a):
    sig=pins(a);g=study.family(a.agent)
    path,parent=obtain(a.m,a.agent)
    msgs,routes=study.questions(g)
    fee=load(study.loc(a.m))['stats'][g]
    assert (fee['data'],fee['index'])==(hx(msgs),hx(routes))
    return sig,path,parent,msgs,routes,fee
def run(mode,*args):
    assert mode in ('run','verify')
    job=os.environ['SLURM_JOB_ID'];tic=time.monotonic()
    if mode=='verify':j,*args=args
    else:j=job
    a=config(*args)
    sig,path,parent,msgs,routes,fee=prepare(a)
    if mode=='run':
        import torch
        from schoollm import loadweights
        from safetensors.torch import load_file
        d=folder(a,j);d.mkdir(exist_ok=False,parents=True);code=panel.snapshot(d,sig)
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(a.m,d,a.seed,a.lr)
        r.reset();r.net.eval();loadweights(r,path)
        expected=load_file(str(path),device='cpu')
        for k,v in r.net.named_parameters():
            if v.requires_grad:assert torch.equal(v.detach().cpu(),expected.pop(k))
        assert not expected and sha(path)==parent['weight']
        print('serving',a.m,a.agent,len(msgs),flush=True)
        outputs=gen.greedy(r,msgs,cap=a.cap,budget=32768)
    else:
        d,s=origin(a,j)
        outputs=load(d/'traces.json')
    stats=base.totals(msgs,routes,outputs)
    assert {**stats,'maxin':max(v['tokens']for v in outputs.values())}=={**stats,**fee}
    assert sig==pins(a)
    if mode=='run':
        print('sealed',put(d/'sealed.json',dict(job=j,pins=sig,env=sha(d/'environment.json'),code=code,parent=parent,
              configuration=vars(a),served=stats,elapsed=time.monotonic()-tic,out=put(d/'traces.json',outputs))))
    else:
        assert s['served']==stats and s['parent']==parent
        tr=panel.FixedSize(t.tokenizer(a.m))
        predictions={k:controls.decode(tr,msg,outputs[k],a)for k,msg in msgs.items()};tr.check()
        trials=dict(routes=routes,proposals=predictions)
        p=dest(a);p.mkdir(parents=True,exist_ok=False)
        print('verified',put(p/'checked.json',dict(job=j,verifier=job,digest=sha(d/'sealed.json'),calls=put(p/'calls.json',trials))))
        assert access(a)[0]==trials
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])

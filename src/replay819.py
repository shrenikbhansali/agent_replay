"""Independently decode the exhaustive joint-index cache. Archive and assessment never share a batch."""
import sqlite3,sys,os,time
import branches818 as study
from branches818 import ROOT,Path,hx,sha,put,load,exp,gen,t,panel,ref,config,POLICIES,controls,base,SETS
OUT=ROOT/'results/program/819'
def dest(a):return OUT/a.m/a.agent
def folder(a,j):return ROOT/'runs'/('_'.join(('replay819',a.m,a.agent,j)))
def pins(a):
    p=study.pins(a.m);f=study.loc(a.m)
    z=load(f)
    assert z['pins']==p and z['source']==exp.read()[2]
    for x in (Path(__file__),Path(study.__file__),f):
        p['files'][str(x.resolve().relative_to(ROOT))]=sha(x)
    return p
def origin(a,j):
    d=folder(a,j);s=load(d/'sealed.json')
    assert s['job']==j and s['configuration']==vars(a)and s['pins']==pins(a)
    assert s['env']==sha(d/'environment.json')and s['code']==sha(d/'source.tar.gz')
    env=load(d/'environment.json')
    assert env['model']==load(ROOT/'env'/(a.m+'.json'))and env['seed']==a.seed and env['rank']==a.rank==8 and env['target']=='full'
    assert s['out']=={v:sha(d/(v+'.json'))for v in SETS}and s['parent']==ref.obtain(a.m,a.agent)[1]
    return d,s
def access(a,part):
    assert part in SETS
    p=dest(a);r=load(p/'checked.json');d,s=origin(a,r['job'])
    f=p/(part+'.json')
    assert r['digest']==sha(d/'sealed.json')and r['calls'][part]==sha(f)
    return load(f),s,sha(p/'checked.json')
def main(mode,*args):
    assert mode in ('run','verify')
    job=os.environ['SLURM_JOB_ID'];tic=time.monotonic()
    if mode=='verify':j,*args=args
    else:j=job
    a=config(*args);v=study.form(a.agent)
    sig=pins(a);plan=load(study.loc(a.m))['stats']
    path,parent=ref.obtain(a.m,a.agent)
    if mode=='run':
        import torch
        from schoollm import loadweights
        from safetensors.torch import load_file
        d=folder(a,j);d.mkdir(exist_ok=False,parents=True);code=panel.snapshot(d,sig)
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(a.m,d,a.seed,a.lr)
        r.reset();r.net.eval();loadweights(r,path)
        expected=load_file(str(path),device='cpu')
        for k,u in r.net.named_parameters():
            if u.requires_grad:assert torch.equal(u.detach().cpu(),expected.pop(k))
        assert not expected and sha(path)==parent['weight']
    else:
        d,s=origin(a,j)
        tr=panel.FixedSize(t.tokenizer(a.m))
    served={};saved={};audit={}
    for part in SETS:
        msgs,routes=study.messages(part,v);fee=plan[part][v]
        assert (fee['data'],fee['index'])==(hx(msgs),hx(routes))
        f=d/(part+'.json')
        if mode=='run':
            outputs=gen.greedy(r,msgs,cap=a.cap,budget=32768)
            saved[part]=put(f,outputs)
        else:
            outputs=load(f)
            predictions={k:controls.decode(tr,msg,outputs[k],a)for k,msg in msgs.items()}
            audit[part]=dict(routes=routes,proposals=predictions)
        stat=base.totals(msgs,routes,outputs)
        assert stat['inputs']==fee['inputs']and stat['n']==fee['n']and stat['distinct']==fee['distinct']
        assert max(x['tokens']for x in outputs.values())==fee['maxin']
        served[part]=stat
        print(mode,a.m,a.agent,part,stat['distinct'],stat['outputs'],round(time.monotonic()-tic,2),flush=True)
    assert sig==pins(a)
    if mode=='run':
        print('sealed',put(d/'sealed.json',dict(job=j,pins=sig,env=sha(d/'environment.json'),code=code,parent=parent,
            configuration=vars(a),served=served,elapsed=time.monotonic()-tic,out=saved)))
    else:
        tr.check()
        assert s['served']==served and s['parent']==parent
        p=dest(a);p.mkdir(parents=True,exist_ok=False)
        print('verified',put(p/'checked.json',dict(job=j,verifier=job,digest=sha(d/'sealed.json'),
            calls={k:put(p/(k+'.json'),audit[k])for k in SETS})))
        for k in SETS:assert access(a,k)[0]==audit[k]
if __name__=='__main__':os.umask(0o077);main(*sys.argv[1:])

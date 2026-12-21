"""Two successive updates from one's own verified actions. No feedback on assessment requests."""
import sqlite3,os,sys,time,math
import reweight882 as learn
from reweight882 import ROOT,Path,hx,put,load,sha,t,inp,gen,config,prior,source,weights,VIEWS,METHODS,start,core
from collect881 import panel,wrapper,ARMS
OUT=ROOT/'results/program/883'
def arms(u):
    assert u in ARMS
    return METHODS+('N'if u in ('X1','Y1')else '')
def dest(m,u,v):return OUT/m/u/v
def folder(m,u,v,j):return ROOT/'runs'/('_'.join(['carry883',m,u,v,j]))
def identity(m,u):
    record,w,s=start.identity(m,u)
    exp,key=start.access(m,u,s)
    assert load(learn.CERT)['proof']==learn.pins()
    sig=dict(files={**s['files'],**learn.pins()},parent=s['parent'],collection=key)
    for p in (Path(__file__),learn.CERT,start.dest(m,u)/'checked.json'):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return record,w,sig,exp
def origin(m,u,v,j,sig):
    assert v in arms(u)
    d=folder(m,u,v,j);z=load(d/'sealed.json')
    assert z['job']==j and z['m']==m and z['u']==u and z['v']==v and z['sig']==sig
    assert z['code']==sha(d/'source.tar.gz')and z['gpu']==start.environment(d,m)and z['env']==sha(d/'environment.json')
    assert z['post']==sha(d/'history.json')
    assert z['adapters']==[sha(d/(p+'.safetensors'))for p in ('one','two')]
    return d,z
def access(m,u,v,sig=None):
    if sig is None:sig=identity(m,u)[2]
    p=dest(m,u,v);f=p/'checked.json';a=load(f)
    d,z=origin(m,u,v,a['gpu'],sig)
    assert a['original']==sha(d/'sealed.json')and a['responses']==sha(p/'responses.json')
    assert a['experience']==sha(p/'experience.json')
    return load(p/'responses.json'),z,sha(f)
def run(m,u,v,j=None):
    assert v in arms(u)
    tic=time.monotonic();slurm=os.environ['SLURM_JOB_ID']
    record,w,sig,experience=identity(m,u)
    a=config(m,'0',u);train=j is None
    if train:
        j=slurm
        import torch
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        d=folder(m,u,v,j);d.mkdir(parents=True,exist_ok=False)
        code=panel.snapshot(d,sig);r=t.actor(m,d,a.seed,a.lr)
        gpu=start.environment(d,m);tr=panel.FixedSize(r.tok)
        wrapper.match(r,w)
        log=[];states=[]
    else:
        d,z=origin(m,u,v,j,sig)
        log=load(d/'history.json')
        tr=panel.FixedSize(t.tokenizer(m));states=z['adapters']
        assert len(log)==len(states)==2
    reports=[];probes=[]
    for i,k in enumerate(('one','two')):
        table,g,c,bill=learn.prepare(tr,record,k,experience,v)
        if train:
            r.net.eval()
            error=core.verify(r,[table[e]for e in g[0]])
            trace=learn.update(a,r,table,g,c)
            states.append(core.save(r,d/(k+'.safetensors')))
            print('update',m,u,v,k,bill['steps'],bill['n'],bill['total_credit'],round(time.monotonic()-tic,2),flush=True)
        else:
            error=log[i]['error'];trace=log[i]['trace']
        assert error<.025
        learn.verify(a,trace,table,g,c,bill)
        assert (i==0 and sig['parent']['sha']!=states[i])or(i==1 and states[i]!=states[i-1])
        fees={};values={}
        for p in (('two','end')if i==0 else ('end',)):
            if train:
                msgs,_=start.public(record,p)
                outputs=gen.greedy(r,msgs,cap=a.cap,budget=32768)
                values[p]=outputs
            else:outputs=log[i]['outputs'][p]
            fees[p]=start.measure(record,p,outputs)
            if p=='two':
                calls=start.decoded(tr,record,p,outputs)
                b,action,ledger=inp.acceptance('two',start.public(record,p)[1],calls)
                future=dict(accept=b,action=action,ledger=ledger)
                assert ledger['covered']>4
            elif not train:probes.append(start.decoded(tr,record,p,outputs))
            print('collected'if train else 'verified',m,u,v,k,p,fees[p]['outputs'],round(time.monotonic()-tic,2),flush=True)
        reports.append(dict(practice=bill,proposals=fees,experience=hx(experience),counts=experience['ledger']))
        if train:log.append(dict(error=error,trace=trace,outputs=values))
        if i==0:experience=future
    tr.check()
    assert identity(m,u)[2]==sig
    if train:
        receipt=dict(m=m,u=u,v=v,job=j,sig=sig,env=sha(d/'environment.json'),code=code,gpu=gpu,adapters=states,
                     post=put(d/'history.json',log),bills=reports,seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated())
        print('sealed',put(d/'sealed.json',receipt),flush=True)
        return
    assert len(probes)==2 and z['bills']==reports
    p=dest(m,u,v);p.mkdir(parents=True,exist_ok=False)
    stamp=put(p/'checked.json',dict(gpu=j,cpu=slurm,responses=put(p/'responses.json',probes),
          experience=put(p/'experience.json',future),original=sha(d/'sealed.json')))
    assert access(m,u,v,sig)[2]==stamp
    print('certified',m,u,v,stamp,flush=True)
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])

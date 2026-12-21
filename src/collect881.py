"""On-policy decisions for the first cohort and common no-update parents."""
import sqlite3,os,sys,time,functools
import source880 as inp
from source880 import ROOT,Path,hx,sha,put,load,panel,wrapper,prior,t,gen,VIEWS,config,ARMS,source,weights
OUT=ROOT/'results/program/881'
def dest(m,u):return OUT/m/u
def folder(m,u,j):return ROOT/'runs'/('_'.join(['collect881',m,u,j]))
def identity(m,u):
    record,w=inp.access(m,u)
    sig=dict(files=record['sig']['files'].copy(),parent=record['parents'][u])
    for p in (Path(__file__),inp.path(m)):sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return record,w,sig
def environment(d,m):
    gpu=wrapper.environment(d,m)
    assert 'H100'in gpu
    return gpu
def origin(m,u,job,sig):
    d=folder(m,u,job);s=load(d/'sealed.json')
    assert s['job']==job and s['u']==u and s['m']==m and sig==s['sig']
    assert s['code']==sha(d/'source.tar.gz')and s['env']==sha(d/'environment.json')and s['gpu']==environment(d,m)
    assert s['out']==sha(d/'predictions.json')
    return d,s
def access(m,u,sig=None):
    if sig is None:sig=identity(m,u)[2]
    p=dest(m,u);f=p/'checked.json';r=load(f)
    d,s=origin(m,u,r['gpu'],sig)
    assert r['original']==sha(d/'sealed.json')and r['feedback']==sha(p/'experience.json')and r['probes']==sha(p/'responses.json')
    return load(p/'experience.json'),sha(f)
@functools.lru_cache(None)
def messages(cycle,stamp):
    msgs,pairs,proof=inp.rollout(cycle)
    assert hx(proof)==stamp
    return msgs,pairs
def public(record,k):
    return messages(k,hx(record['suites'][k]['proof']))
def measure(record,k,x):
    msgs,pairs=public(record,k)
    bill=prior.prior.totals(msgs,pairs,x)
    assert bill['inputs']==record['suites'][k]['stats']['n']
    return bill
def decoded(tr,record,k,x):
    msgs,pairs=public(record,k)
    result={z:wrapper.decode(tr,q,x[z],160)for z,q in msgs.items()}
    assert hx([result[z]['digest']for z in msgs])==hx([x[z]['digest']for z in msgs])
    return result
def collect(m,u,job=None):
    start=time.monotonic();slurm=os.environ['SLURM_JOB_ID']
    record,w,sig=identity(m,u);a=config(m,'0',u)
    assert a.cap==160 and a.lr==.0001 and a.batch==16 and a.rank==8
    if job is None:
        import torch
        d=folder(m,u,slurm);d.mkdir(exist_ok=False,parents=True)
        code=panel.snapshot(d,sig);r=t.actor(m,d,a.seed,a.lr)
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        gpu=environment(d,m)
        wrapper.match(r,w)
        output={};bills={}
        for k in ('one','end'):
            msgs,_=public(record,k)
            output[k]=gen.greedy(r,msgs,cap=a.cap,budget=32768)
            bills[k]=measure(record,k,output[k])
            print('collected',m,u,k,bills[k]['outputs'],round(time.monotonic()-start,2),flush=True)
        assert sha(w)==sig['parent']['sha']and sig==identity(m,u)[2]
        print('sealed',put(d/'sealed.json',dict(job=slurm,u=u,m=m,sig=sig,code=code,env=sha(d/'environment.json'),
              gpu=gpu,out=put(d/'predictions.json',output),bills=bills,seconds=time.monotonic()-start)),flush=True)
        return
    d,s=origin(m,u,job,sig);tr=panel.FixedSize(t.tokenizer(m))
    raw=load(d/'predictions.json')
    assert s['bills']=={k:measure(record,k,raw[k])for k in ('one','end')}
    out={k:decoded(tr,record,k,raw[k])for k in ('one','end')}
    reward,answers,ledger=inp.acceptance('one',public(record,'one')[1],out['one'])
    assert ledger['covered']>0
    experience=dict(accept=reward,action=answers,ledger=ledger)
    assert sha(w)==sig['parent']['sha']and sig==identity(m,u)[2]
    tr.check();p=dest(m,u);p.mkdir(exist_ok=False,parents=True)
    stamp=put(p/'checked.json',dict(cpu=slurm,gpu=job,feedback=put(p/'experience.json',experience),
           probes=put(p/'responses.json',out['end']),original=sha(d/'sealed.json')))
    assert access(m,u,sig)==(experience,stamp)
    print('verified',m,u,stamp,flush=True)
if __name__=='__main__':os.umask(0o077);collect(*sys.argv[1:])

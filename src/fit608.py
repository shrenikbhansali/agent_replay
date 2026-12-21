"""Per-action learning with the 597 game schedule. One finite seven-stage fit per job."""
import sqlite3,os,sys,time,collections
import primitives607 as pre
from primitives607 import ROOT,Path,put,hx,load,sha,data,panel,t,lib,NS,demo,lang
OUT=ROOT/'results/program/608'
def config(m,v):
    assert v in pre.CHOICES
    a=demo.options(m);a.v=v
    return a
def pins(a):
    sig=pre.pins(a.m)
    for p in (Path(__file__),pre.OUT/a.m/'audit.json'):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
def folder(a,job):return ROOT/'runs'/('fit608_'+a.m+'_'+a.v+'_'+job)
def path(d,i):return d/(str(i)+'.safetensors')
def dest(a):return OUT/a.m/a.v
def reference(a,j):
    d=folder(a,j);p=load(d/'seal.json')
    assert p['job']==j and p['pins']==pins(a)and vars(a)==load(d/'args.json')
    assert p['archive']==sha(d/'source.tar.gz') and p['trace']==sha(d/'trace.json')
    assert p['env']==sha(d/'environment.json')
    x=load(d/'environment.json')
    assert x['seed']==a.seed and x['rank']==a.rank and x['model']==load(ROOT/'env'/(a.m+'.json'))and x['target']=='full'
    return d,p
def approved(a,j):
    d,p=reference(a,j)
    z=dest(a)/j/'checked.json';r=load(z)
    assert r['job']==j and r['file']==sha(d/'seal.json') and p['charges']==r['charges']
    return d,r['charges'],sha(z)
def run(mode,*args):
    start=time.monotonic();assert mode in ('verify','fit')
    if mode=='verify':j,*args=args
    else:j=os.environ['SLURM_JOB_ID']
    a=config(*args);sig=pins(a);d=folder(a,j)
    if mode=='fit':
        import torch
        from schoollm import save,verify
        from lmcore import now
        d.mkdir(exist_ok=False,parents=True);archive=panel.snapshot(d,sig);put(d/'args.json',vars(a))
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(a.m,d,a.seed,a.lr);tr=r.tok
        r.reset();r.net.eval()
        assert all(torch.equal(x,y)for x,y in zip(r.params,r.initial))
        records=[]
    else:
        d,old=reference(a,j);tr=panel.FixedSize(t.tokenizer(a.m));records=load(d/'trace.json')
    rows,schedule,audit,root=pre.approved(tr,a.m,a.v)
    print('stages',len(schedule),len(rows),sum(map(len,schedule)),round(time.monotonic()-start,1),flush=True)
    charges=[];prev='base'
    for i,order in enumerate(schedule):
        out=path(d,i)
        if mode=='fit':
            r.net.eval();before=now()
            error=verify(r,[rows[k]for k in order[0]])
            trace=t.learn(r,rows,order,a);stamp=save(r,out)
            records.append(dict(check=error,weights=stamp,seconds=now()-before,steps=trace))
        record=records[i];trace=record['steps']
        assert record['check']<.025 and record['seconds']>0 and record['weights']==sha(out)
        t.check(a,rows,order,trace)
        fee=audit['stages'][i]
        assert len(trace)==fee['steps']and sum(x['n']for x in trace)==fee['slots']*2
        for u,v in (('inp','inputs'),('out','outputs'),('padded','padded')):
            assert sum(x[u]for x in trace)==fee[v]
        charges.append(dict(start=prev,weights=record['weights'],budget=fee,seconds=record['seconds']))
        prev=record['weights']
        print(mode,a.v,i,fee['slots'],round(record['seconds'],2),round(time.monotonic()-start,2),flush=True)
    assert len(records)==len(charges)==7 and sig==pins(a)
    if mode=='fit':
        print('sealed',put(d/'seal.json',dict(job=j,archive=archive,env=sha(d/'environment.json'),trace=put(d/'trace.json',records),
              pins=sig,charges=charges,source=root,seconds=time.monotonic()-start)))
    else:
        tr.check()
        assert old['charges']==charges and old['source']==root
        print('verified',put(dest(a)/j/'checked.json',dict(validator=os.environ['SLURM_JOB_ID'],job=j,file=sha(d/'seal.json'),
                charges=charges,seconds=time.monotonic()-start)))
        assert approved(a,j)[1]==charges
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

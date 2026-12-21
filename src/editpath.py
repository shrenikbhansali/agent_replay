"""326. Score unseen public probes using exact earlier LoRA checkpoints. No terminal outcomes enter prediction."""
from inspect_reader import Inputs,source,Tour,ROOT,sha,read,write,path,checkfile,prompt,sources
from inspect_audit import locate
import numpy as np,sys,os,json,time
from pathlib import Path
from types import SimpleNamespace
from functools import lru_cache
def code():
    return sources()+[ROOT/'src'/p for p in ['editpath.py','inspect_audit.py','mms_probe.py','inspect_cycle.py']]+[ROOT/'notes'/'326_path_pre.md']
def name(job):return 'path326_'+job
def located(job):
    d,=[p for p in (ROOT/'runs').glob(name(job)+'_*')if(p/'done.json').exists()]
    return d
def inputs(pool):
    # Public queries only. Do not read the training feedback table.
    db=Tour('train')
    ids=source(pool)
    probes=[u for i,u in enumerate(ids)if i%5==4 and db.menu(u)]
    assert len(probes)==600
    test=Tour('dev')
    assert len(test.uids)==678 and not set(ids)&set(test.uids)
    return db,ids,probes,test
def prompts(w,ids):
    def query(u,j,v):return prompt(w.menu(u)[j],w.read(u,j)if v else None)
    return [query(u,j,v)for u in ids for v in range(2)for j in range(4)]
def base(job):
    d=locate(job);q=SimpleNamespace(**read(d/'args.json'))
    m=read(d/'done.json')
    checked=read(d/'reader_check.json')
    assert checked['job']==job and checked['done']==sha(d/'done.json')and checked['code']==sha(ROOT/'src/inspect_audit.py')
    assert q.kind=='binary'and q.seed==319 and q.steps in (48,300)
    pinned=read(d/'hashes.json')
    for p in sources():assert pinned[p.name]==sha(p)
    if q.steps==300:assert read(d/'cycle_check.json')['check']==sha(d/'reader_check.json')
    return d,q,m
def incoming(d,m,db,ids):
    arr=[]
    for t in range(4):
        n='arrive'+str(t)
        y=checkfile(d/(n+'.npy'),m['files'][n])
        ind=[j for j in range(750*t,750*(t+1))if db.menu(ids[j])]
        assert y.shape==(len(ind),2,4)
        arr.append(y[(np.array(ind)%5)==4])
    x=np.stack(arr)
    assert x.shape==(4,150,2,4)
    return x
def encode(v):
    import hashlib
    return hashlib.sha256(b'\0'.join(s.encode()for s in v)).hexdigest()
def run(job,prev='none'):
    from lmcore import make_run,now,meta
    from skill_prior import get_reader
    from mms_probe import attach
    from device_eval import fixed
    import torch
    torch.use_deterministic_algorithms(True)
    d,q,m=base(job)
    t0=now();n=name(job)
    dst=make_run(n,SimpleNamespace(reader=job,prev=prev),code())
    db,ids,pr,dev=inputs(q.pool)
    assert ids==m['train']['ids']and dev.uids==m['dev']['ids']
    X=incoming(d,m,db,ids)
    assert m['dev']['sigs']==dev.sigs
    val=prompts(db,pr)+prompts(dev,dev.uids)
    assert len(val)==(600+678)*8
    sig=encode(val)
    r=get_reader('olmo'+q.size,q.seed,dst)
    r.check_suffix(val[:9]);r.net.eval()
    hashes={};fees=[];chain=''
    for t in range(4):
        tic=now()
        if t>0:
            ck=d/('adapter'+str(t-1))/'adapter_model.safetensors'
            assert sha(ck)==m['adapters'][t-1]
            attach(r,ck)
        if t==0 and prev!='none':
            old=located(prev);a=read(old/'done.json')
            assert a['prompts']==sig and a['pool']==q.pool and a['size']==q.size and a['reader']==prev
            v=checkfile(old/'t0.npy',a['arrays']['t0'])
            chain=sha(old/'done.json')
        else:
            r.net.eval();before=dict(r.counts)
            v=fixed(r,val,48).reshape(1278,2,4)
            costs={k:a-before[k]for k,a in r.counts.items()}
            fees.append(dict(stage=t,wall=now()-tic,**costs))
        y=v[150*t:150*(t+1)]
        error=float(np.max(abs(y-X[t])))
        k='t'+str(t)
        f=dst/(k+'.npy');np.save(f,v);hashes[k]=sha(f)
        print('reproduced',job,k,len(y),error,round(now()-t0,3),flush=True)
        assert np.array_equal(y,X[t])
    assert r.counts['steps']==0 and sum(z['eval']for z in fees)==r.counts['eval']
    final=dict(name=n,reader=job,prev=prev,prior=chain,pool=q.pool,size=q.size,steps=q.steps,
        check=sha(d/'reader_check.json'),probes=pr,prompts=sig,arrays=hashes,costs=fees,wall=now()-t0,
        peak=torch.cuda.max_memory_allocated()/2**20,counts=r.counts)
    meta(dst/'done.json',final)
    print('complete',job,final['counts'],round(final['wall'],3),flush=True)
def load(job):
    d,q,m=base(job);dest=located(job);z=read(dest/'done.json');pins=read(dest/'hashes.json')
    for f in code():assert pins[f.name]==sha(f)
    assert z['check']==sha(d/'reader_check.json')and z['reader']==job and z['size']==q.size and z['pool']==q.pool
    if z['prev']!='none':
        other=located(z['prev'])
        assert z['prior']==sha(other/'done.json')and z['arrays']['t0']==sha(other/'t0.npy')
    return d,q,m,z,np.stack([checkfile(dest/(v+'.npy'),z['arrays'][v])for v in ('t0','t1','t2','t3')])
def audit(job):
    d,q,m,z,L=load(job)
    db,ids,pr,dev=inputs(q.pool)
    assert pr==z['probes']and m['dev']['ids']==dev.uids
    assert encode(prompts(db,pr)+prompts(dev,dev.uids))==z['prompts']
    x=incoming(d,m,db,ids)
    for t in range(4):
        assert np.array_equal(x[t],L[t,150*t:150*(t+1)])
        if t:
            key='cal'+str(t-1)
            assert np.array_equal(L[t,:64],checkfile(d/(key+'.npy'),m['files'][key]))
    assert L.shape==(4,1278,2,4)and np.isfinite(L).all()
    print('verified',job,sha(located(job)/'done.json'),z['counts']['eval'],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='check':
        for job in sys.argv[2:]:audit(job)
    else:run(*sys.argv[1:])


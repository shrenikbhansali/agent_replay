"""Use the matched 466 Zephyr adapters for the same local rule prompts as in 469."""
from board469 import DOC,ROOT,read,sha,load,write,SEEDS,tok
from gen469 import requests
from board466 import load as board
from train466 import verify_run
from pathlib import Path
from types import SimpleNamespace as NS
import os,sys
OUT=ROOT/'results/program/473/zd'
def files():
    return [Path(__file__)]+[ROOT/'src'/(n+'.py')for n in ('board469','board466','gen469','train466','sql_write','lmcore','schoollm')]+[
        ROOT/'notes/469_pre.md',ROOT/'notes/469_replication.md',ROOT/'env/zd.json']
def params(k,d,m):
    k=int(k)
    assert k in SEEDS and d.isdigit()and m.isdigit()and d!=m
    return NS(k=k,d=d,m=m,batch=40,budget=24576,limit=160,arms='DMB'if k==SEEDS[0]else'DM')
def name(a):return f'zephyr473_{a.k}'
def proof(a,v,replay=False):
    if v=='B':return None,dict(model=sha(ROOT/'env/zd.json'))
    p,z=verify_run(v,a.k,getattr(a,v.lower()),replay)
    return p,dict(name=p.name,adapter=z['adapter'],receipt=sha(p/'complete.json'))
def run(*argv):
    import torch
    from lmcore import Reader,make_run,meta,now
    from schoollm import decode,loadweights
    torch.backends.cuda.enable_cudnn_sdp(False);torch.set_num_threads(3)
    start=now();a=params(*argv);z=load();batch=requests(z)
    dest=make_run(name(a),a,files());r=Reader('zd',a.k,dest,labels=tuple(board()['labels']['zd']),target='full',rank=8,lr=1.e-4)
    rec=dict(job=os.environ['SLURM_JOB_ID'],board=sha(DOC),out={},setup=now()-start)
    for v in a.arms:
        p,key=proof(a,v)
        r.reset()
        if p:loadweights(r,p/'adapter.safetensors')
        y=dest/(v+'.jsonl')
        cost=decode(r,batch,y,a.batch,a.budget,a.limit)
        rec['out'][v]=dict(proof=key,output=sha(y),cost=cost,peak=torch.cuda.max_memory_allocated()/2**20)
        print('generated',a.k,v,cost,round(now()-start,2),flush=True)
    rec.update(wall=now()-start)
    meta(dest/'complete.json',rec)
    print('done',name(a),rec['wall'])
def paths():return {p.name:sha(p)for p in files()+[DOC,ROOT/'src/exercisecheck.py',ROOT/'src/draftcheck.py']}
def seal(jobs):
    from exercisecheck import records
    assert len(jobs)==len(set(jobs))==3
    tr=tok('zd');batch=requests(load());gen={};proofs=[]
    for job in jobs:
        [f]=(ROOT/'runs').glob('zephyr473_*_'+job+'/complete.json')
        d=f.parent;r=read(f);x=read(d/'args.json')
        a=params(x['k'],x['d'],x['m']);env=read(d/'environment.json')
        assert env['model']==read(ROOT/'env/zd.json')and env['rank']==8 and env['seed']==a.k
        assert x==vars(a)and d.name==name(a)+'_'+job and r['job']==job and r['board']==sha(DOC)
        pins=read(d/'hashes.json')
        assert pins=={p.name:sha(p)for p in files()} and all(sha(d/'code'/s)==x for s,x in pins.items())
        for v in a.arms:
            p=d/(v+'.jsonl');info=r['out'][v];arm=v+str(a.k)
            assert arm not in gen and info['proof']==proof(a,v,True)[1] and info['output']==sha(p)
            gen[arm]=records(tr,p,batch,info['cost'],a.batch,a.budget,a.limit)
        proofs.append(dict(run=d.name,digest=sha(f),cost=r['out']))
    assert sorted(gen)==sorted(['B3731']+[v+str(k)for k in SEEDS for v in 'DM'])
    print('sealed',write(OUT/'seal.json',dict(files=paths(),proof=proofs,digest=write(OUT/'responses.json',gen))))
def grade():
    from eval473 import finish
    lock=OUT/'seal.json';z=read(lock)
    assert z['files']==paths()and z['digest']==sha(OUT/'responses.json')
    assert all(sha(ROOT/'runs'/v['run']/'complete.json')==v['digest']for v in z['proof'])
    gen=read(OUT/'responses.json')
    finish(OUT,gen,{k:k[0]for k in gen},('MD','DB','MB'),lock)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='seal':seal(sys.argv[2:])
    elif sys.argv[1]=='grade':grade()
    else:run(*sys.argv[1:])

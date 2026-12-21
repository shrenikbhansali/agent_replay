"""Apply the preregistered wording grid to the Zephyr replications."""
from template474 import CODES,board,files as templates
from zephyr473 import ROOT,OUT,DOC,read,write,sha,SEEDS,tok,verify_run,board as model_data,paths as earlier
from pathlib import Path
from types import SimpleNamespace as NS
import os,sys
DEST=ROOT/'results/program/481'
OLD={3731:['7843325','7843326'],3732:['7843569','7843570'],3733:['7843571','7843572']}
def params(v,k):
    k=int(k)
    assert k in SEEDS and v in ('D','M')
    return NS(v=v,k=k,train=OLD[k]['DM'.index(v)],batch=40,budget=24576,limit=160)
def name(a):return f'wording481_{a.v}_{a.k}'
def files():
    return list(dict.fromkeys(templates()+[Path(__file__),ROOT/'notes/481_pre.md',ROOT/'env/zd.json']+
            [ROOT/'src'/(x+'.py')for x in ('zephyr473','train466','board466','lmcore')]))
def prep():
    from sql_write import pack
    data,_=board();tr=tok('zd')
    packed=pack(data,tr,3936)
    print('checked',len(packed),'max',max(len(x)for _,x in packed),'files',len(files()))
    assert len(set(p.name for p in files()))==len(files())
def run(*argv):
    import torch
    from lmcore import Reader,make_run,meta,now
    from schoollm import loadweights,decode
    torch.backends.cuda.enable_cudnn_sdp(False);torch.set_num_threads(3)
    start=now();a=params(*argv);data,_=board()
    d=make_run(name(a),a,files())
    r=Reader('zd',a.k,d,labels=tuple(model_data()['labels']['zd']),target='full',rank=8,lr=1.e-4)
    p,z=verify_run(a.v,a.k,a.train)
    loadweights(r,p/'adapter.safetensors')
    y=d/'out.jsonl';cost=decode(r,data,y,a.batch,a.budget,a.limit)
    rec=dict(job=os.environ['SLURM_JOB_ID'],source=sha(p/'complete.json'),adapter=z['adapter'],out=sha(y),
        cost=cost,wall=now()-start,peak=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',rec);print('done',rec)
def paths():
    return {p.name:sha(p)for p in files()+[ROOT/'src/exercisecheck.py',ROOT/'src/draftcheck.py',OUT/'seal.json']}
def seal(jobs):
    from exercisecheck import records
    data,idx=board();tr=tok('zd')
    assert len(jobs)==len(set(jobs))==6
    s=read(OUT/'seal.json');assert earlier()==s['files']and sha(OUT/'responses.json')==s['digest']
    old=read(OUT/'responses.json')
    gen={};proof=[]
    for job in jobs:
        [f]=(ROOT/'runs').glob('wording481_*_'+job+'/complete.json')
        d=f.parent;r=read(f);t=read(d/'args.json');a=params(t['v'],t['k'])
        assert t==vars(a)and d.name==name(a)+'_'+job and r['job']==job
        env=read(d/'environment.json')
        assert env['model']==read(ROOT/'env/zd.json')and env['rank']==8 and env['target']=='full'and env['seed']==a.k
        p,z=verify_run(a.v,a.k,a.train);pins=read(d/'hashes.json')
        assert r['source']==sha(p/'complete.json')and r['adapter']==z['adapter']
        assert pins=={x.name:sha(x)for x in files()} and all(sha(d/'code'/n)==q for n,q in pins.items())
        y=d/'out.jsonl';assert r['out']==sha(y)
        outputs=records(tr,y,data,r['cost'],a.batch,a.budget,a.limit)
        key=a.v+str(a.k);assert 'O'+key not in gen
        gen['O'+key]=old[key]
        for c in CODES:gen[c+key]={u:outputs[v]for u,v in idx[c].items()}
        proof.append(dict(source=d.name,digest=sha(f),cost=r['cost']))
    assert len(gen)==36
    print('sealed',write(DEST/'seal.json',dict(files=paths(),proof=proof,outputs=write(DEST/'responses.json',gen))))
def grade():
    from eval473 import finish
    lock=DEST/'seal.json';s=read(lock)
    assert paths()==s['files']and s['outputs']==sha(DEST/'responses.json')
    assert all(sha(ROOT/'runs'/p['source']/'complete.json')==p['digest']for p in s['proof'])
    g=read(DEST/'responses.json')
    pairs=[(c+'M',c+'D')for c in 'O'+CODES]+[(c+v,'O'+v)for c in CODES for v in 'DM']
    finish(DEST,g,{k:k[:2]for k in g},pairs,lock)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='prepare':prep()
    elif sys.argv[1]=='seal':seal(sys.argv[2:])
    elif sys.argv[1]=='grade':grade()
    else:run(*sys.argv[1:])

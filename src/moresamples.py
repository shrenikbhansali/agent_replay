"""390. Replicate same-three-call alternative using two further samples at a fixed temperature."""
from rep373 import ROOT,OUT,SEEDS,read,sha,write,tasks,TASKS,args as older,name as prevname,files as prevfiles,NS
from schoollm import loadweights
import os,sys,json,numpy as np
from resample import decode
HERE=OUT/'sample390'
def draws(k):
    assert k in SEEDS[1:]
    base={'A':('D',380100),'B':('D',380200),'C':('M',380300),'E':('M',380400)}
    return {g:(v,seed+1000*(k-3731))for g,(v,seed)in base.items()}
def files(s):return prevfiles(s)+[ROOT/'src'/'moresamples.py',ROOT/'notes'/'390_sampling_pre.md',ROOT/'src'/'resample.py',ROOT/'notes'/'380_sampling_pre.md']
def name(s,v,k):return f'sample390_{s}_{v}_{k}'
def args(s,v,k):
    assert s in ('1','7')and v in ('D','M')
    return NS(size=s,variant=v,seed=k,limit=160,temperature=.7,top_p=1.,top_k=0)
def prior(s,v,k):
    [p]=(ROOT/'runs').glob(prevname(s,v,k)+'_*/complete.json')
    d=p.parent;r=read(p)
    assert read(d/'args.json')==vars(older(s,v,k))and d.name.endswith('_'+r['job'])
    h=read(d/'hashes.json')
    assert h=={q.name:sha(q)for q in prevfiles(s)}and all(sha(d/'code'/f)==t for f,t in h.items())
    assert r['adapter']==sha(d/'adapter.safetensors')and r['requests']==sha(TASKS)
    assert not r['cudnn']
    return d,r
def run(s,v,k):
    import torch
    from skill_prior import get_reader
    from lmcore import make_run,meta,now
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_num_threads(3);t0=now()
    k=int(k);a=args(s,v,k);p,z=prior(s,v,k)
    d=make_run(name(s,v,k),a,files(s))
    r=get_reader('olmo'+s,a.seed,d,lr=1.e-4)
    r.reset();loadweights(r,p/'adapter.safetensors')
    out=dict(cudnn=torch.backends.cuda.cudnn_sdp_enabled(),requests=sha(TASKS),model=sha(p/'complete.json'),
        adapter=z['adapter'],job=os.environ['SLURM_JOB_ID'],routes={})
    for g,(b,seed)in draws(k).items():
        f=d/(g+'.jsonl')
        cost=decode(r,tasks(b),f,seed,limit=a.limit)
        out['routes'][g]=dict(cost=cost,output=sha(f),seed=seed,base=b)
        print('sampled',s,v,g,cost,flush=True)
    out.update(elapsed=now()-t0,memory=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',out)
    print('complete',s,v,round(out['elapsed'],1),out['memory'])
if __name__=='__main__':run(*sys.argv[1:])

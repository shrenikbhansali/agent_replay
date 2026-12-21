"""Complete a fixed call array for the experiment on memory sharing."""
from call414 import (ROOT,TASKS,PLAN,items,cached,sha,files as previous,args,prior,loadweights,sample,
                     SEEDS,os,sys)
from rep373 import OUT
HERE=OUT/'sharing439'
# Lower case or digits keep every generated name distinct across the primary comparisons.
GREEDY={'near':'MJK','rand':'XUV'}
SLOTS={'M':'MCE','J':'Jij','K':'Kkl','X':'XRS','U':'Umn','V':'Vop'}
def files(s):return previous(s)+[ROOT/'notes'/'439_shared_memory_pre.md',ROOT/'src'/'call439.py']
def name(s,v,k):return f'sharing439_{s}_{v}_{k}'
def draws(k):
    assert k in SEEDS
    pairs=[(g,f)for f in 'JKUV'for g in SLOTS[f][1:]]
    return {g:(f,4390000+(k-3731)*1000+100*j)for j,(g,f)in enumerate(pairs)}
def run(s,v,k):
    import torch
    from skill_prior import get_reader
    from lmcore import make_run,meta,now
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_num_threads(3);t0=now()
    k=int(k);a=args(s,v,k);p,z=prior(s,v,k);table=cached()
    d=make_run(name(s,v,k),a,files(s))
    r=get_reader('olmo'+s,a.seed,d,lr=1.e-4)
    r.reset();loadweights(r,p/'adapter.safetensors')
    out=dict(cudnn=torch.backends.cuda.cudnn_sdp_enabled(),requests=sha(TASKS),model=sha(p/'complete.json'),
        adapter=z['adapter'],job=os.environ['SLURM_JOB_ID'],plan=sha(PLAN),routes={})
    for g,(b,seed)in draws(k).items():
        f=d/(g+'.jsonl');x=items(table,b)
        cost=sample(r,x,f,seed,limit=a.limit)
        out['routes'][g]=dict(cost=cost,output=sha(f),seed=seed,base=b)
        print('decoded',s,v,k,g,cost,round(now()-t0,1),flush=True)
    out.update(elapsed=now()-t0,memory=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',out)
    print('complete',s,v,k,round(out['elapsed'],1),out['memory'])
if __name__=='__main__':run(*sys.argv[1:])

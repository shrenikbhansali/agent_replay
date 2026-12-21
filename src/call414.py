"""414. Separate order, example substitutions and sampling on the same frozen learner."""
from prompts414 import ROOT,HERE,NEW,PLAN,items,cached,files as inputfiles,sha,write,TASKS
from moresamples import NS,SEEDS,files as previous,read,prior,loadweights,decode as sample
from schoollm import decode as greedy
import os,sys
def files(s):return previous(s)+[p for p in inputfiles()if p.suffix in ('.py','.md')]+[ROOT/'src'/'call414.py']
def name(s,v,k):return f'alternatives414_{s}_{v}_{k}'
def args(s,v,k):
    assert s in ('1','7')and v in ('D','M')and k in SEEDS
    return NS(size=s,variant=v,seed=k,limit=160,temperature=.7,top_p=1.,top_k=0)
def draws(k):return {**{g:(g,None)for g in NEW},'R':('X',k*1000+500),'S':('X',k*1000+600)}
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
        if seed is None:cost=greedy(r,x,f,limit=a.limit)
        else:cost=sample(r,x,f,seed,limit=a.limit)
        out['routes'][g]=dict(cost=cost,output=sha(f),seed=seed,base=b)
        print('decoded',s,v,k,g,cost,round(now()-t0,1),flush=True)
    out.update(elapsed=now()-t0,memory=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',out)
    print('complete',s,v,k,round(out['elapsed'],1),out['memory'])
if __name__=='__main__':run(*sys.argv[1:])

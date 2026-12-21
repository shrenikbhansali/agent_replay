"""379. The same model, training seed, optimizer, targets, and deployment as 363 and 366."""
from pairbank import ROOT,DATA,sha,read,write,SEED,OUT,path,planned,trials,COND,inputs
from contextlm import TASKS,tasks,batches,tokenize,NS
from schoollm import verify,teach,save,decode
import os,sys
ROUTES='DMXG'
def name(s,v):return f'paired379_{s}_{v}'
def args(s,v):
    assert s in ('1','7')and v in COND
    return NS(size=s,condition=v,seed=SEED,steps=144,batch=16,rank=8,peak=1.e-4,limit=160)
def files(s):return [q for q in inputs(s)if q.suffix in ('.py','.md')]+[ROOT/'src'/'pairlearn.py']
def run(s,v):
    import torch
    from skill_prior import get_reader
    from lmcore import make_run,meta,now
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_num_threads(3);t0=now()
    a=args(s,v);rows=trials(s,v)
    d=make_run(name(s,v),a,files(s))
    r=get_reader('olmo'+s,a.seed,d,lr=a.peak)
    assert r.net.get_base_model().model is r.decoder
    r.reset()
    z=tokenize(r.tok,rows)
    order=batches(a.seed,len(z),steps=a.steps,batch=a.batch)
    print('prefix',s,v,len(z),sum(len(p)for u,p,t in z),round(now()-t0,1),flush=True)
    out=dict(cudnn=torch.backends.cuda.cudnn_sdp_enabled(),corpus=sha(DATA),plan=sha(path(s)),requests=sha(TASKS),
        begin=verify(r,z))
    hist=teach(r,z,order,a.peak)
    out.update(end=verify(r,z),adapter=save(r,d/'adapter.safetensors'),trace=write(d/'train.json',dict(steps=order,stats=hist)),
        trained=now()-t0,job=os.environ['SLURM_JOB_ID'])
    meta(d/'trained.json',out)
    print('trained',s,v,round(out['trained'],1),flush=True)
    out['routes']={}
    for g in ROUTES:
        p=d/(g+'.jsonl')
        cost=decode(r,tasks(g),p,limit=a.limit)
        out['routes'][g]=dict(cost=cost,output=sha(p))
        print('decoded',v,g,cost,flush=True)
    out.update(elapsed=now()-t0,memory=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',out)
    print('complete',s,v,round(out['elapsed'],1),out['memory'])
if __name__=='__main__':run(*sys.argv[1:])

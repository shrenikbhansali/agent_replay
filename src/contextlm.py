"""366. Match the prefix-only 363 optimizer and deployment on three templates."""
from contextbank import DATA,files,records,VARS,TYPES
from refreshlm import scripts as common,NS,tasks,SEED,ROOT,TASKS,sha,read,write,batches,tokenize,save,verify,teach,decode
import sys,os,numpy as np
def name(s,v):return f'context366_{s}_{v}'
def scripts(s):
    return common(s)+[p for p in files()if p.suffix in ('.py','.md')]+[ROOT/'src'/'contextlm.py']
def args(s,v):
    assert s in ('1','7')and v in VARS
    return NS(size=s,variant=v,seed=SEED,steps=144,rank=8,batch=16,peak=1.e-4,limit=160)
def run(s,v):
    import torch
    from skill_prior import get_reader
    from lmcore import make_run,meta,now
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_num_threads(3);t0=now()
    a=args(s,v);d=make_run(name(s,v),a,scripts(s))
    r=get_reader('olmo'+s,SEED,d,lr=a.peak)
    assert r.net.get_base_model().model is r.decoder
    r.reset()
    data=tokenize(r.tok,records(v))
    order=batches(SEED,len(data),steps=a.steps,batch=a.batch)
    print('prefix',v,len(data),round(now()-t0,1),flush=True)
    out=dict(cudnn=torch.backends.cuda.cudnn_sdp_enabled(),corpus=sha(DATA),requests=sha(TASKS),begin=verify(r,data))
    hist=teach(r,data,order,a.peak)
    out.update(end=verify(r,data),adapter=save(r,d/'adapter.safetensors'),trace=write(d/'train.json',dict(steps=order,stats=hist)),
         trained=now()-t0,job=os.environ['SLURM_JOB_ID'])
    meta(d/'trained.json',out)
    print('trained',s,v,round(out['trained'],1),flush=True)
    out['routes']={}
    for g in TYPES:
        p=d/(g+'.jsonl')
        cost=decode(r,tasks(g),p,limit=a.limit)
        out['routes'][g]=dict(cost=cost,output=sha(p))
        print('decoded',v,g,cost,flush=True)
    out.update(elapsed=now()-t0,memory=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',out)
    print('complete',s,v,round(out['elapsed'],1),out['memory'])
if __name__=='__main__':run(*sys.argv[1:])

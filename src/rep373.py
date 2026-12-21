"""373. Replicate the intervention on demonstration context under independent learner seeds."""
from contextlm import ROOT,DATA,TASKS,read,write,sha,SEED,tokenize,tasks,batches,records,scripts as previous,NS
from schoollm import verify,teach,save,decode
from contextbank import D
import sys,os
SEEDS=(3731,3732,3733)
VARS='DMX'
WAYS='DMXG'
OUT=D/'reps373'
def files(s):return previous(s)+[ROOT/'notes'/'373_overlap_pre.md',ROOT/'src'/'rep373.py']
def name(s,v,k):return f'replicate373_{s}_{v}_{k}'
def args(s,v,k):
    assert s in ('1','7')and v in VARS and len(v)==1 and k in SEEDS
    return NS(size=s,condition=v,seed=k,steps=144,batch=16,rank=8,peak=1.e-4,limit=160)
def run(s,v,k):
    import torch
    from lmcore import make_run,meta,now
    from skill_prior import get_reader
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_num_threads(3);t0=now()
    a=args(s,v,k);d=make_run(name(s,v,k),a,files(s))
    r=get_reader('olmo'+s,k,d,lr=a.peak)
    assert r.net.get_base_model().model is r.decoder
    r.reset()
    z=tokenize(r.tok,records(v))
    steps=batches(k,len(z),steps=a.steps,batch=a.batch)
    print('prefix',s,v,k,len(z),round(now()-t0,1),flush=True)
    out=dict(cudnn=torch.backends.cuda.cudnn_sdp_enabled(),corpus=sha(DATA),requests=sha(TASKS),begin=verify(r,z))
    hist=teach(r,z,steps,a.peak)
    out.update(end=verify(r,z),adapter=save(r,d/'adapter.safetensors'),trace=write(d/'train.json',dict(steps=steps,stats=hist)),
         trained=now()-t0,job=os.environ['SLURM_JOB_ID'])
    meta(d/'trained.json',out)
    print('trained',s,v,k,round(out['trained'],1),flush=True)
    out['routes']={}
    for g in WAYS:
        p=d/(g+'.jsonl')
        cost=decode(r,tasks(g),p,limit=a.limit)
        out['routes'][g]=dict(cost=cost,output=sha(p))
        print('decoded',v,k,g,cost,flush=True)
    out.update(elapsed=now()-t0,memory=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',out)
    print('complete',s,v,k,round(out['elapsed'],1),out['memory'])
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]))

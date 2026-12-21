"""420. Train on accepted tool workflows and propose new ones. No reference answer access."""
from work420 import ROOT,HERE,PLAN,read,write,sha,NS,load,train,tasks,VERS,SEEDS
from schoollm import scripts,batches,tokenize,teach,verify,save,decode as greedy
from resample import decode as sample
import sys,os
def files(s):
    return scripts(s)+[ROOT/'notes'/'420_graph_pre.md']+[ROOT/'src'/(t+'.py')for t in
        ['work420','model420','resample','refresh','graph_tasks','graph_split','solver_data']]
def args(s,v,k):
    assert s in ('1','7')and v in ('D','M')and k in SEEDS
    return NS(size=s,train=v,seed=k,steps=187,rank=8,batch=16,peak=1.e-4,limit=160,temperature=.7,top_k=0,top_p=1.)
def name(a):return f'workflow420_{a.size}_{a.train}_{a.seed}'
def ways(k):
    return {**{g:(g,None)for g in VERS},**{g:(u,k*1000+z)for g,u,z in
        [('A','D',100),('B','D',200),('C','M',300),('E','M',400)]}}
def run(s,v,k):
    import torch
    from lmcore import make_run,meta,now
    from skill_prior import get_reader
    t0=now();torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_num_threads(3)
    k=int(k);a=args(s,v,k);p=load()
    d=make_run(name(a),a,files(s))
    r=get_reader('olmo'+s,a.seed,d,lr=a.peak)
    assert r.net.get_base_model().model is r.decoder
    r.reset()
    z=tokenize(r.tok,train(p,v));steps=batches(a.seed,len(z),steps=a.steps,batch=a.batch)
    print('prefix',s,v,k,len(z),round(now()-t0,1),flush=True)
    out=dict(cudnn=torch.backends.cuda.cudnn_sdp_enabled(),corpus=sha(PLAN),begin=verify(r,z),job=os.environ['SLURM_JOB_ID'])
    hist=teach(r,z,steps,a.peak)
    out.update(end=verify(r,z),adapter=save(r,d/'adapter.safetensors'),trace=write(d/'train.json',dict(steps=steps,stats=hist)),
        trained=now()-t0)
    meta(d/'trained.json',out)
    print('trained',s,v,k,round(out['trained'],1),flush=True)
    out['routes']={}
    for g,(b,seed)in ways(k).items():
        q=d/(g+'.jsonl');x=tasks(p,b)
        cost=greedy(r,x,q,limit=a.limit)if seed is None else sample(r,x,q,seed,limit=a.limit)
        out['routes'][g]=dict(cost=cost,output=sha(q),base=b,seed=seed)
        print('generated',s,v,k,g,cost,round(now()-t0,1),flush=True)
    out.update(elapsed=now()-t0,memory=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',out)
    print('complete',s,v,k,round(out['elapsed'],1),out['memory'])
if __name__=='__main__':run(*sys.argv[1:])

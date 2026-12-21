"""413. Training on precisely the prior text targets. Separate sampling runs use frozen adapters."""
from rep373 import ROOT,OUT,DATA,TASKS,NS
from rep373 import read,write,sha,tokenize,records,batches,tasks,files as earlier,WAYS,verify,save,decode
from schoollm import adjust,stepsizes,supervise,loadweights
from resample import decode as sample
import math,sys,os
SIZE='13'
SEEDS=(4131,4132,4133)
HERE=OUT/'scale413'
def files():
    return earlier(SIZE)+[ROOT/'src'/'scale413.py',ROOT/'src'/'resample.py',ROOT/'notes'/'413_scale_pre.md']
def settings(stage,v,k):
    assert v in ('D','M')and k in SEEDS and stage in ('train','sample')
    return NS(size=SIZE,condition=v,stage=stage,seed=k,steps=144,batch=16,rank=8,peak=1.e-4,limit=160,
              micro=4096,temperature=.7,top_k=0,top_p=1.)
def name(a):return f'scale413_{a.stage}_{a.condition}_{a.seed}'
def draws(k):
    assert k in SEEDS
    return {g:(v,k*1000+offset)for g,v,offset in [('A','D',100),('B','D',200),('C','M',300),('E','M',400)]}
def frozen(a):
    [p]=(ROOT/'runs').glob(name(a)+'_*/complete.json')
    d=p.parent;r=read(p)
    assert read(d/'args.json')==vars(a)and d.name.endswith('_'+r['job'])
    h=read(d/'hashes.json')
    assert h=={q.name:sha(q)for q in files()}and all(sha(d/'code'/f)==t for f,t in h.items())
    assert r['requests']==sha(TASKS)and not r['cudnn']
    if a.stage=='train':
        assert r['adapter']==sha(d/'adapter.safetensors')and r['corpus']==sha(DATA)
    return d,r

def teach(r,data,order,peak,micro):
    import torch
    from lmcore import now
    r.reset();r.net.train()
    t=now();log=[]
    for j,batch in enumerate(order):
        rows=[data[i]for i in batch]
        l=adjust(j,len(order),peak)
        for group in r.opt.param_groups:group['lr']=l
        r.opt.zero_grad(set_to_none=True)
        n=sum(len(row[2])for row in rows);real=sum(len(row[1])for row in rows)
        avg=0;used=0
        for z in stepsizes(rows,tokens=micro):
            loss,k=supervise(r,z);used+=k
            (loss/n).backward()
            avg+=loss.detach()
        grad=float(torch.nn.utils.clip_grad_norm_(r.params,1.,error_if_nonfinite=True))
        r.opt.step()
        log.append(dict(loss=float(avg/n),input=real,output=n,padded=used,grad=grad,lr=l))
        if j%24==0 or j==len(order)-1:print('train',j+1,round(log[-1]['loss'],4),round(grad,3),round(l,8),round(now()-t,1),flush=True)
    r.opt.zero_grad(set_to_none=True)
    return log
def run(stage,v,k):
    import torch
    from lmcore import make_run,meta,now
    from skill_prior import get_reader
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_num_threads(3);t0=now()
    a=settings(stage,v,int(k));src=None
    if stage=='sample':src,prior=frozen(settings('train',v,a.seed))
    d=make_run(name(a),a,files())
    r=get_reader('olmo'+SIZE,a.seed,d,lr=a.peak)
    assert r.net.get_base_model().model is r.decoder
    r.reset()
    out=dict(cudnn=torch.backends.cuda.cudnn_sdp_enabled(),requests=sha(TASKS),job=os.environ['SLURM_JOB_ID'])
    if stage=='train':
        z=tokenize(r.tok,records(v));steps=batches(a.seed,len(z),steps=a.steps,batch=a.batch)
        print('prefix',SIZE,v,k,len(z),round(now()-t0,1),flush=True)
        out.update(corpus=sha(DATA),begin=verify(r,z))
        hist=teach(r,z,steps,a.peak,a.micro)
        out.update(end=verify(r,z),adapter=save(r,d/'adapter.safetensors'),trace=write(d/'train.json',dict(steps=steps,stats=hist)),
                   trained=now()-t0)
        meta(d/'trained.json',out)
        print('trained',SIZE,v,k,round(out['trained'],1),flush=True)
        out['routes']={}
        for g in WAYS:
            p=d/(g+'.jsonl')
            cost=decode(r,tasks(g),p,limit=a.limit)
            out['routes'][g]=dict(cost=cost,output=sha(p))
            print('decoded',v,k,g,cost,flush=True)
    else:
        r.reset();loadweights(r,src/'adapter.safetensors')
        out.update(adapter=prior['adapter'],model=sha(src/'complete.json'),routes={})
        for g,(b,seed)in draws(a.seed).items():
            p=d/(g+'.jsonl')
            cost=sample(r,tasks(b),p,seed,limit=a.limit)
            out['routes'][g]=dict(cost=cost,output=sha(p),seed=seed,base=b)
            print('sampled',SIZE,v,k,g,cost,flush=True)
    out.update(elapsed=now()-t0,memory=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',out)
    print('complete',stage,SIZE,v,k,round(out['elapsed'],1),out['memory'])
if __name__=='__main__':run(*sys.argv[1:])


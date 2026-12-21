"""372. Switch to an independently trained review adapter at the second call."""
from fixform import ROOT,OUT,SEED,TRAIN,CONTROLS,METHODS,stage,path,common,getdata,read,write,sha
from refreshlm import complete,scripts as shared,NS,loadweights,verify,save,decode,batches,tokenize,teach
import sys,os
def inputs(s,k):return list(dict.fromkeys([path(s,'beg'),path(s,stage(k))]))
def files(s):
    return shared(s)+[p for p in common()if p.suffix in ('.md','.py')]+[ROOT/'src'/'fixlm.py']
def name(s,k):return f'review372_{s}_{k}'
def args(s,k):
    assert k in METHODS and s in ('1','7')
    return NS(size=s,kind=k,seed=SEED,rank=8,limit=160,steps=144 if k in TRAIN else 0,batch=16,peak=1.e-4)
def run(s,k):
    import torch
    from lmcore import make_run,meta,now
    from skill_prior import get_reader
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_num_threads(3);start=now()
    a=args(s,k);source={p.name:sha(p)for p in inputs(s,k)}
    d=make_run(name(s,k),a,files(s))
    r=get_reader('olmo'+s,a.seed,d,lr=a.peak)
    assert r.net.get_base_model().model is r.decoder
    r.reset()
    rows,requests=getdata(s,k)
    result=dict(inputs=source,cudnn=torch.backends.cuda.cudnn_sdp_enabled(),job=os.environ['SLURM_JOB_ID'])
    if a.steps:
        data=tokenize(r.tok,rows)
        assert len(data)==2271
        steps=batches(a.seed,len(data),steps=a.steps,batch=a.batch)
        print('rows',s,k,len(data),round(now()-start,1),flush=True)
        result['begin']=verify(r,data)
        stats=teach(r,data,steps,a.peak)
        result.update(end=verify(r,data),adapter=save(r,d/'adapter.safetensors'),trace=write(d/'train.json',dict(steps=steps,stats=stats)))
    elif k=='live':
        base,res=complete(s,'adapt','fit')
        loadweights(r,base/'adapter.safetensors')
        result.update(model=sha(base/'complete.json'),adapter=res['adapter'])
    else:assert k=='raw'
    result['trained']=now()-start
    meta(d/'state.json',result)
    print('ready',s,k,round(result['trained'],1),flush=True)
    result['outputs']={}
    for g,z in requests.items():
        p=d/(g+'.jsonl')
        c=decode(r,z,p,limit=a.limit)
        result['outputs'][g]=dict(cost=c,output=sha(p))
        print('decoded',s,k,g,c,flush=True)
    result.update(elapsed=now()-start,peak=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',result)
    print('complete',s,k,round(result['elapsed'],1),result['peak'],flush=True)
if __name__=='__main__':run(*sys.argv[1:])

"""363. Fresh model versions from the same prefix. No calibration requests during training."""
from refresh import ROOT,HOME,read,write,sha,inputs,SEED,TASKS,BANK,get,tasks,PROMPTS
from schoollm import scripts as common,loadweights,batches,decode,tokenize,save,verify,teach,NS
import sys,os,time,math,json
def scripts(size):return common(size)+[q for q in inputs()if q.suffix in ('.py','.md')]+[ROOT/'src'/'refreshlm.py']
def name(size,version,route):return f'refresh363_{size}_{version}_{route}'
def args(s,v,g):
    assert s in ('1','7','13')and v in ('base','adapt')and(g in PROMPTS or (g=='fit'and v=='adapt'))
    return NS(size=s,version=v,route=g,seed=SEED,steps=144 if v=='adapt'else 0,rank=8,batch=16,peak=1.e-4,limit=160)
def complete(s,v,g):
    [p]=(ROOT/'runs').glob(name(s,v,g)+'_*/complete.json')
    d=p.parent;r=read(p)
    assert read(d/'args.json')==vars(args(s,v,g))and d.name.endswith('_'+r['job'])
    files=read(d/'hashes.json')
    assert files=={q.name:sha(q)for q in scripts(s)}
    assert all(sha(d/'code'/q)==h for q,h in files.items())
    if g=='fit':
        assert r['adapter']==sha(d/'adapter.safetensors')and r['trace']==sha(d/'train.json')and r['corpus']==sha(BANK)
    else:
        assert r['output']==sha(d/'outputs.jsonl')and r['prompts']==sha(TASKS)
        if v=='adapt':
            a,y=complete(s,'adapt','fit')
            assert r['model']==sha(a/'complete.json')and r['adapter']==y['adapter']
    return d,r
def run(s,v,g):
    import torch
    from skill_prior import get_reader
    from lmcore import make_run,meta,now
    # Keep attention dispatch independent of the cuDNN graph that failed during 360.
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_num_threads(3);start=now()
    a=args(s,v,g)
    d=make_run(name(s,v,g),a,scripts(s))
    r=get_reader('olmo'+s,a.seed,d,lr=a.peak)
    assert r.net.get_base_model().model is r.decoder
    r.reset()
    out=dict(cudnn=torch.backends.cuda.cudnn_sdp_enabled())
    assert not out['cudnn']
    if g=='fit':
        data=tokenize(r.tok,get(BANK)['examples'])
        order=batches(a.seed,len(data),steps=a.steps,batch=a.batch)
        print('corpus',len(data),max(len(q)+len(y)for u,q,y in data),round(now()-start,2),flush=True)
        out['begin']=verify(r,data)
        out['corpus']=sha(BANK)
        hist=teach(r,data,order,a.peak)
        out['end']=verify(r,data)
        out['adapter']=save(r,d/'adapter.safetensors')
        out['trace']=write(d/'train.json',dict(steps=order,stats=hist))
    else:
        if v=='adapt':
            base,res=complete(s,v,'fit')
            loadweights(r,base/'adapter.safetensors')
            out['model']=sha(base/'complete.json');out['adapter']=res['adapter']
        path=d/'outputs.jsonl'
        out['prompts']=sha(TASKS)
        out['cost']=decode(r,tasks(g),path,limit=a.limit)
        out['output']=sha(path)
    out['job']=os.environ['SLURM_JOB_ID']
    out['elapsed']=now()-start;out['memory']=torch.cuda.max_memory_allocated()/2**20
    meta(d/'complete.json',out)
    print('complete',s,v,g,round(out['elapsed'],1),out.get('cost'),flush=True)
if __name__=='__main__':run(*sys.argv[1:])

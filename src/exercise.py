"""369. Regenerate first attempts on prior approvals with either the original or the current agent."""
from contextbank import D,DATA,read,write,sha,ROOT,SEED,files as contextfiles
from refreshlm import scripts as common,complete,loadweights,decode,NS
import sys,os
OUT=D/'replay369'
def name(s,v,g):return f'first369_{s}_{v}_{g}'
def files(s):
    return common(s)+[p for p in contextfiles()if p.suffix in ('.py','.md')]+[
         ROOT/'notes'/'369_repair_pre.md',ROOT/'src'/'exercise.py']
def args(s,v,g):
    assert v in ('adapt','base')and s in ('1','7')and g in 'DM'and len(g)==1
    return NS(size=s,version=v,route=g,seed=SEED,rank=8,peak=1.e-4,limit=160)
def inputs(g):
    z=read(DATA)
    assert z['inputs']=={p.name:sha(p)for p in contextfiles()}
    a=[[u,z['prompts'][u][g]]for u,q,r in z['examples']]
    assert len(a)==2271
    return a
def run(s,v,g):
    import torch
    from lmcore import make_run,meta,now
    from skill_prior import get_reader
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_num_threads(3);start=now()
    a=args(s,v,g)
    d=make_run(name(s,v,g),a,files(s))
    r=get_reader('olmo'+s,a.seed,d,lr=a.peak)
    assert r.net.get_base_model().model is r.decoder
    r.reset()
    out=dict(cudnn=torch.backends.cuda.cudnn_sdp_enabled(),source=sha(DATA))
    assert not out['cudnn']
    if v=='adapt':
        base,res=complete(s,v,'fit')
        loadweights(r,base/'adapter.safetensors')
        out['model']=sha(base/'complete.json');out['adapter']=res['adapter']
    p=d/'outputs.jsonl'
    out['cost']=decode(r,inputs(g),p,limit=a.limit)
    out.update(output=sha(p),job=os.environ['SLURM_JOB_ID'],elapsed=now()-start,memory=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',out)
    print('complete',s,v,g,round(out['elapsed'],1),out.get('cost'),flush=True)
if __name__=='__main__':run(*sys.argv[1:])

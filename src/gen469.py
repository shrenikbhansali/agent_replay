"""One greedy decision per active local convention. No reference variants at inference."""
from board469 import DOC,OUT,ROOT,sha,read,load,SEEDS,prior
from types import SimpleNamespace as NS
from pathlib import Path
import os,sys
def files():
    return [ROOT/'src'/(x+'.py')for x in ('gen469','board469','lmcore','sql_write','schoollm','skill_prior','moresamples','rep373')]+[ROOT/'notes/469_pre.md']
def args(s,k,v):
    k=int(k)
    assert s in ('1','7')and k in SEEDS and v in ('D','M','X','B','DM','XB','DMX','DMXB')
    if 'B'in v:assert k==SEEDS[0]
    return NS(s=s,k=k,v=v,batch=40,budget=24576,limit=160)
def tag(a):return f'local469_{a.s}_{a.k}_{a.v}'
def proof(a,v):
    if v=='B':return None,dict(model=sha(ROOT/'env'/('olmo'+a.s+'.json')))
    p,z=prior(a.s,v,a.k)
    return p,dict(adapter=z['adapter'],name=p.name,receipt=sha(p/'complete.json'))
def requests(doc):return [(u,doc['rows'][u]['prompt'])for u in doc['ids']]
def run(*argv):
    import torch
    from lmcore import make_run,meta,now
    from skill_prior import get_reader
    from schoollm import decode,loadweights
    torch.backends.cuda.enable_cudnn_sdp(False);torch.set_num_threads(3)
    t=now();a=args(*argv);z=load();data=requests(z)
    d=make_run(tag(a),a,files());r=get_reader('olmo'+a.s,a.k,d,lr=1.e-4)
    receipt=dict(job=os.environ['SLURM_JOB_ID'],board=sha(DOC),arms={},setup=now()-t)
    for v in a.v:
        p,key=proof(a,v)
        r.reset()
        if p:loadweights(r,p/'adapter.safetensors')
        dest=d/(v+'.jsonl')
        cost=decode(r,data,dest,batch=a.batch,toks=a.budget,limit=a.limit)
        print('generated',a.k,v,cost,round(now()-t,2),flush=True)
        receipt['arms'][v]=dict(proof=key,cost=cost,output=sha(dest),peak=torch.cuda.max_memory_allocated()/2**20)
    receipt.update(seconds=now()-t)
    meta(d/'complete.json',receipt)
    print('done',tag(a),round(receipt['seconds'],2))
if __name__=='__main__':run(*sys.argv[1:])

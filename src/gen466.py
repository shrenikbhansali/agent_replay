"""Three-by-three generation on the novel development conditions, no answer key access."""
from board466 import ROOT,OUT,DOC,MODELS,load,sha,read,prior,SEEDS
from types import SimpleNamespace as NS
from pathlib import Path
import os,sys,itertools
def files():
    return [ROOT/'src'/(x+'.py')for x in ('gen466','board466','world465','sample461','schema461','sql_write','lmcore','schoollm',
        'moresamples','rep373','train466')]+[ROOT/'notes/466_pre.md',ROOT/'notes/466_replication.md']
def name(a):return f'meaning466_{a.m}_{a.v}_{a.k}'
def params(m,v,k,job='old'):
    k=int(k)
    assert m in MODELS and v in ('D','M')and k in SEEDS
    assert job.isnumeric() if m=='zd' else job=='old'
    return NS(m=m,v=v,k=k,job=job,batch=48,budget=24576,limit=160,temp=.7)
def priorinfo(a,replay=False):
    if a.m=='zd':
        from train466 import verify_run
        p,z=verify_run(a.v,a.k,a.job,replay=replay)
    else:p,z=prior(a.m[-1],a.v,a.k)
    return p,dict(path=p.name,receipt=sha(p/'complete.json'),adapter=z['adapter'])
def jobs(a,doc):
    ids=doc['ids'];row=doc['rows']
    yield 'OB00',[(u,row[u]['prompts']['B'])for u in ids],None
    for i,c in itertools.product(range(3),repeat=2):
        pairs=[(u,row[u]['prompts']['N'+str(i)])for u in ids]
        yield 'ON'+str(i)+str(c),pairs,({u:f'466|{u}|{a.k}|{i}|{c}'for u in ids} if c else None)
def run(*argv):
    import torch
    from lmcore import Reader,make_run,meta,now
    from schoollm import loadweights
    from sample461 import unit,decode
    torch.backends.cuda.enable_cudnn_sdp(False);torch.set_num_threads(3)
    unit()
    start=now();doc=load();a=params(*argv)
    p,proof=priorinfo(a);dest=make_run(name(a),a,files())
    r=Reader(a.m,a.k,dest,labels=tuple(doc['labels'][a.m]),target='full',rank=8,lr=1e-4)
    r.reset();loadweights(r,p/'adapter.safetensors')
    assert r.decoder is r.net.get_base_model().model
    z=dict(job=os.environ['SLURM_JOB_ID'],proof=proof,inputs=sha(DOC),setup=now()-start,routes={})
    for code,items,streams in jobs(a,doc):
        target=dest/(code+'.jsonl')
        cost=decode(r,items,target,None,None,streams,a.batch,a.budget,a.limit)
        z['routes'][code]=dict(cost=cost,output=sha(target))
        print('generated',code,cost,round(now()-start,2),flush=True)
    z.update(seconds=now()-start,peak=torch.cuda.max_memory_allocated()/2**20)
    meta(dest/'complete.json',z)
    print('done',name(a),round(z['seconds'],2),z['peak'])
if __name__=='__main__':run(*sys.argv[1:])

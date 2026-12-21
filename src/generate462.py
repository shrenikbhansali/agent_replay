"""Frozen independent-cell transfer panel with a repeated prompt control."""
from board462 import ROOT,OUT,DOC,load,read,sha,prior,SEEDS
from types import SimpleNamespace as NS
from pathlib import Path
import sys,os,itertools
def sources():
    return [ROOT/'src'/(s+'.py') for s in ('board462','sample461','schema461','generate462','skill_prior','lmcore',
       'sql_write','schoollm','moresamples','rep373')]+[ROOT/'notes/462_design.md']
def args(v,k,stage='grid',part='0',n='1'):
    k=int(k);part=int(part);n=int(n)
    assert v in ('D','M')and k in SEEDS and stage in ('profile','grid')and 0<=part<n<=6
    return NS(v=v,k=k,stage=stage,part=part,n=n,batch=40,budget=24576,limit=192,temp=.7)
def tag(a):return f'bird462_{a.v}_{a.k}_{a.stage}_{a.part}_{a.n}'
def reuse(g,j,c):
    if g=='R' and (not j or not c):return 'ON0'+str(c)
    return 'O'+g+str(j)+str(c)
def jobs(a,doc):
    ids=doc['ids'][:32]if a.stage=='profile'else doc['ids'][a.part::a.n]
    yield 'OB00',[(u,doc['rows'][u]['prompts']['B'])for u in ids],None
    for g,j,c in itertools.product('NR',range(3),range(3)):
        key='O'+g+str(j)+str(c)
        if key!=reuse(g,j,c):continue
        if a.stage=='profile' and (g!='N' or j!=0):continue
        rows=[(u,doc['rows'][u]['prompts']['N'+str(j if g=='N'else 0)])for u in ids]
        streams={u:f'462|{u}|{a.k}|{j}|{c}' for u in ids}if c else None
        yield key,rows,streams
def run(*argv):
    import torch
    from skill_prior import get_reader
    from lmcore import make_run,meta,now
    from schoollm import loadweights
    from sample461 import decode,unit
    unit()
    torch.backends.cuda.enable_cudnn_sdp(False);torch.set_num_threads(3)
    a=args(*argv);t=now();doc=load()
    ad=doc['adapters'][a.v+str(a.k)];p,z=prior('7',a.v,a.k)
    assert ad==dict(folder=p.name,receipt=sha(p/'complete.json'),adapter=z['adapter'])
    out=make_run(tag(a),a,sources())
    r=get_reader('olmo7',a.k,out,lr=1.e-4)
    r.reset();loadweights(r,p/'adapter.safetensors')
    receipt=dict(ad=ad,board=sha(DOC),job=os.environ['SLURM_JOB_ID'],routes={},setup=now()-t)
    for key,rows,streams in jobs(a,doc):
        path=out/(key+'.jsonl')
        cost=decode(r,rows,path,None,None,streams,a.batch,a.budget,a.limit)
        print(key,cost,round(now()-t,1),flush=True)
        receipt['routes'][key]=dict(cost=cost,output=sha(path))
    receipt.update(seconds=now()-t,peak=torch.cuda.max_memory_allocated()/2**20)
    meta(out/'complete.json',receipt)
    print('done',tag(a),round(receipt['seconds'],2),receipt['peak'])
if __name__=='__main__':run(*sys.argv[1:])

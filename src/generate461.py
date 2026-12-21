"""Generate complete public grids, no access to grades or database contents."""
from board461 import ROOT,OUT,MAN,load,SEEDS,CONDITIONS,GRIDS,read,write,sha,prior
from types import SimpleNamespace as NS
import sys,os,itertools,json
def config(v,k,design,condition='NLP',stage='grid'):
    assert v in ('D','M') and int(k)in SEEDS and stage in ('grid','profile','independent')
    assert condition in ('N','L','P','NLP') and design in ('O','C','OC')
    return NS(v=v,k=int(k),stage=stage,design=design,condition=condition,batch=48,budget=25000,limit=160,temp=.7)
def tag(a):return f'panel461_{a.v}_{a.k}_{a.design}_{a.condition}_{a.stage}'
def sources():
    return [ROOT/'src'/p for p in ['board461.py','sample461.py','schema461.py','generate461.py','skill_prior.py',
      'lmcore.py','sql_write.py','schoollm.py','moresamples.py','rep373.py']]+[ROOT/'notes'/'461_pre.md',OUT/'distribution.json']
def library():
    lib=ROOT/'.grammar461'/'llguidance'
    return {p.name:sha(p)for p in [*lib.glob('*.py'),lib/'_lib.abi3.so']}
def workloads(a,d):
    ids=d['ids'][:32] if a.stage=='profile'else d['ids']
    for mask,g,j,col in itertools.product(a.design,a.condition,range(1 if a.stage=='profile'else 3),range(3)):
        rows=[(u,d['selected'][u]['prompts'][g+str(j)])for u in ids]
        key=mask+g+str(j)+str(col)
        suffix=('|'+str(j)) if a.stage=='independent'else ''
        rng={u:f'461|{a.k}|{col}|{u}{suffix}'for u in ids}if col else None
        yield key,rows,rng
def run(*args):
    import torch
    from skill_prior import get_reader
    from lmcore import make_run,meta,now
    from schoollm import loadweights
    from sample461 import initialize,decode,unit
    unit()
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_num_threads(3)
    t0=now();a=config(*args);d=load()
    p,z=prior('7',a.v,a.k)
    ad=d['adapters'][a.v+str(a.k)]
    assert ad==dict(folder=p.name,receipt=sha(p/'complete.json'),adapter=z['adapter'])
    out=make_run(tag(a),a,sources())
    r=get_reader('olmo7',a.k,out,lr=1.e-4)
    r.reset();loadweights(r,p/'adapter.safetensors')
    assert r.net.get_base_model().model is r.decoder
    dbs={u:t['db']for u,t in d['selected'].items()}
    store=initialize(r,d['fields'],dbs.values())if 'C'in a.design else None
    record=dict(ad=ad,files=library(),board=sha(MAN),job=os.environ['SLURM_JOB_ID'],routes={},setup=now()-t0)
    print('setup',tag(a),round(record['setup'],2),flush=True)
    for key,rows,rng in workloads(a,d):
        path=out/(key+'.jsonl')
        cost=decode(r,rows,path,dbs,store if key[0]=='C'else None,rng,a.batch,a.budget,a.limit)
        record['routes'][key]=dict(cost=cost,output=sha(path))
        print('generated',key,cost,round(now()-t0,2),flush=True)
    record.update(seconds=now()-t0,peak=torch.cuda.max_memory_allocated()/2**20)
    meta(out/'complete.json',record)
    print('done',tag(a),round(record['seconds'],2),record['peak'])
if __name__=='__main__':run(*sys.argv[1:])

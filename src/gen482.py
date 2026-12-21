"""Commit model actions on a fixed public manifest; no database execution in this process."""
from board482 import ROOT,DOC,OUT,sha,read,write,load,files as incoming,tok
from prompt481 import OLD
from board466 import load as info
from train466 import verify_run
from moresamples import prior,SEEDS
from pathlib import Path
from types import SimpleNamespace as NS
import sys,os
def params(m,v,k):
    k=int(k)
    assert m in ('olmo7','zd')and v in ('D','M')and k in SEEDS
    return NS(m=m,v=v,k=k,batch=48,tokens=24576,limit=160)
def weights(a):
    return prior('7',a.v,a.k) if a.m=='olmo7' else verify_run(a.v,a.k,OLD[a.k]['DM'.index(a.v)])
def files():
    return list(dict.fromkeys(incoming()+[Path(__file__),DOC,ROOT/'env/zd.json',ROOT/'env/olmo7.json']+
          [ROOT/'src'/(n+'.py')for n in ('lmcore','schoollm','sql_write','train466','prompt481','moresamples','skill_prior')]))
def name(a):return f'action482_{a.m}_{a.v}_{a.k}'
def reader(a,d):
    from lmcore import Reader
    from skill_prior import get_reader
    if a.m=='olmo7':return get_reader(a.m,a.k,d,lr=1.e-4)
    r=Reader('zd',a.k,d,labels=tuple(info()['labels']['zd']),target='full',rank=8,lr=1.e-4)
    r.reset()
    return r
def run(*argv):
    import torch
    from lmcore import now,make_run,meta
    from schoollm import loadweights,decode
    torch.backends.cuda.enable_cudnn_sdp(False);torch.set_num_threads(3)
    start=now();a=params(*argv);z=load()
    d=make_run(name(a),a,files());r=reader(a,d)
    p,key=weights(a)
    loadweights(r,p/'adapter.safetensors')
    out=d/'out.jsonl';cost=decode(r,sorted(z['pool'].items()),out,a.batch,a.tokens,a.limit)
    receipt=dict(job=os.environ['SLURM_JOB_ID'],data=sha(DOC),adapter=key['adapter'],prior=sha(p/'complete.json'),answers=sha(out),
             cost=cost,wall=now()-start,peak=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',receipt);print('done',receipt)
def check(job,tr,expected):
    from exercisecheck import records
    [f]=(ROOT/'runs').glob('action482_*_'+job+'/complete.json')
    d=f.parent;r=read(f);t=read(d/'args.json');a=params(t['m'],t['v'],t['k'])
    assert t==vars(a) and d.name==name(a)+'_'+job and r['job']==job and r['data']==sha(DOC)
    env=read(d/'environment.json')
    assert env['model']==read(ROOT/'env'/(a.m+'.json'))and env['rank']==8 and env['target']=='full'and env['seed']==a.k
    p,key=weights(a)
    assert r['prior']==sha(p/'complete.json')and r['adapter']==key['adapter']
    pins=read(d/'hashes.json')
    assert pins=={x.name:sha(x)for x in files()}and all(sha(d/'code'/n)==s for n,s in pins.items())
    out=d/'out.jsonl';assert r['answers']==sha(out)
    data=records(tr,out,expected,r['cost'],a.batch,a.tokens,a.limit)
    return a,data,dict(source=d.name,digest=sha(f),cost=r['cost'],wall=r['wall'],peak=r['peak'])
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

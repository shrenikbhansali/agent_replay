"""Train rank-eight readers on a fixed bank with varied assignment to current requests."""
from board490 import ROOT,OUT,DOC,load,training,report,files as inputs,sha,read,write,Path,digest,SEEDS,tok,os,sys
from gen482 import reader
from types import SimpleNamespace as NS
import math
def files():
    return inputs()+[Path(__file__),DOC,ROOT/'env/olmo7.json',ROOT/'env/zd.json',ROOT/'src/lmcore.py',
             ROOT/'src/skill_prior.py',ROOT/'src/gen482.py']
def params(m,v,k):
    k=int(k)
    assert k in SEEDS and m in ('olmo7','zd')and v in ('L','W')
    return NS(m=m,k=k,v=v,steps=144,batch=16,rank=8,peak=1.e-4)
def name(a):return f'assignment490_{a.m}_{a.v}_{a.k}'
def corpus(a,tr):
    doc=load();panels,measured,orders=training()
    assert all(doc[k]==v for k,v in measured.items())
    encoded,desc=report(tr,panels,orders)
    assert desc==doc['models'][a.m]
    steps=orders[a.k]
    assert digest(steps)==doc['counts'][str(a.k)]['order']
    return encoded[a.v],steps
def audit(a,rows,steps,stats):
    from schoollm import adjust,stepsizes
    assert len(steps)==len(stats)==a.steps
    for i,(idx,record)in enumerate(zip(steps,stats)):
        section=[rows[j]for j in idx]
        assert len(section)==a.batch and record['lr']==adjust(i,a.steps,a.peak)
        assert math.isfinite(record['grad'])and 0<record['loss']<100
        assert record['input']==sum(len(x)for u,x,y in section)and record['output']==sum(len(y)for u,x,y in section)
        assert record['padded']==sum(len(g)*(max(len(x)+len(y)for u,x,y in g)-1)for g in stepsizes(section))
def run(*argv):
    import torch
    from lmcore import now,make_run,meta
    from schoollm import teach,verify,save
    torch.backends.cuda.enable_cudnn_sdp(False);torch.set_num_threads(3)
    start=now();a=params(*argv)
    d=make_run(name(a),a,files());r=reader(a,d);r.reset()
    rows,steps=corpus(a,r.tok)
    receipt=dict(job=os.environ['SLURM_JOB_ID'],roster=sha(DOC),begin=verify(r,rows),setup=now()-start)
    stats=teach(r,rows,steps,a.peak)
    audit(a,rows,steps,stats)
    receipt.update(end=verify(r,rows),adapter=save(r,d/'adapter.safetensors'),
        trace=write(d/'train.json',dict(steps=steps,stats=stats)),seconds=now()-start,peak=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',receipt);print('trained',receipt,flush=True)
def check(m,v,k,job,full=False):
    a=params(m,v,k);d=ROOT/'runs'/(name(a)+'_'+job);r=read(d/'complete.json')
    assert r['job']==job and r['roster']==sha(DOC)and r['adapter']==sha(d/'adapter.safetensors')
    assert max(r['begin'],r['end'])<.025 and r['trace']==sha(d/'train.json')
    env=read(d/'environment.json')
    assert read(d/'args.json')==vars(a)and env['seed']==a.k and env['rank']==8 and env['target']=='full'
    assert env['model']==read(ROOT/'env'/(a.m+'.json'))
    pins=read(d/'hashes.json')
    assert pins=={q.name:sha(q)for q in files()}and all(sha(d/'code'/n)==h for n,h in pins.items())
    if full:
        rows,steps=corpus(a,tok(m))
        trace=read(d/'train.json');assert steps==trace['steps']
        audit(a,rows,steps,trace['stats'])
    return d,r
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

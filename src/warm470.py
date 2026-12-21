"""Acquire a shared initial adapter on the 1,887 untouched approvals."""
from board470 import ROOT,load,sha,read,write,SEEDS,TYPES,BANK,DOC,get,files as board
from schoollm import tokenize,batches,verify,teach,save,adjust
from types import SimpleNamespace as NS
import math,sys,os
def files():
    return board()+[DOC]+[ROOT/'src'/(n+'.py')for n in ('warm470','schoollm','lmcore','skill_prior')]+[ROOT/'env/olmo7.json']
def name(k):return f'prior470_{k}'
def params(k):
    assert k in SEEDS
    return NS(model='olmo7',k=k,steps=144,batch=16,rank=8,peak=1e-4)
def corpus(tr,doc):
    raw=get(BANK)['examples']
    pairs={u:(u,p,y)for u,p,y in raw}
    train=doc['common']
    extra=[u for b in TYPES for v in 'FR' for u in doc['bundles'][b]['sets'][v]]
    assert len(train)==1887 and len(extra)==384 and len(train+extra)==len(set(train+extra))==len(pairs)==2271
    assert set(train+extra)==set(pairs)
    return tokenize(tr,[pairs[u]for u in train])
def run(k):
    import torch
    from lmcore import make_run,meta,now
    from skill_prior import get_reader
    torch.backends.cuda.enable_cudnn_sdp(False);torch.set_num_threads(3)
    a=params(k);start=now();doc=load()
    dst=make_run(name(k),a,files())
    r=get_reader(a.model,k,dst,lr=a.peak)
    assert r.net.get_base_model().model is r.decoder
    r.reset()
    data=corpus(r.tok,doc)
    steps=batches(k,len(data),steps=a.steps,batch=a.batch)
    receipt=dict(job=os.environ['SLURM_JOB_ID'],dataset=sha(DOC),setup=now()-start,begin=verify(r,data))
    trace=teach(r,data,steps,a.peak)
    receipt.update(end=verify(r,data),adapter=save(r,dst/'adapter.safetensors'),trace=write(dst/'train.json',dict(steps=steps,stats=trace)),
        seconds=now()-start,peak=torch.cuda.max_memory_allocated()/2**20)
    meta(dst/'complete.json',receipt)
    print('trained',receipt)
def check(steps,stats,ids,doc,peak):
    assert len(stats)==len(steps)
    for j,(i,t)in enumerate(zip(steps,stats)):
        assert t['lr']==adjust(j,len(stats),peak)and math.isfinite(t['grad']) and 0<t['loss']<100
        assert t['input']==sum(doc['sizes'][ids[o]][0]for o in i)
        assert t['output']==sum(doc['sizes'][ids[o]][1]for o in i)
def prior(k,job,doc):
    a=params(k);p=ROOT/'runs'/(name(k)+'_'+job)
    rec=read(p/'complete.json');env=read(p/'environment.json')
    assert rec['job']==job and rec['dataset']==sha(DOC)and max(rec['begin'],rec['end'])<.025
    assert read(p/'args.json')==vars(a) and env['seed']==k and env['rank']==8 and env['target']=='full'
    assert env['model']==read(ROOT/'env/olmo7.json')
    assert rec['adapter']==sha(p/'adapter.safetensors')and rec['trace']==sha(p/'train.json')
    pins=read(p/'hashes.json')
    assert pins=={q.name:sha(q)for q in files()} and all(sha(p/'code'/q)==z for q,z in pins.items())
    z=read(p/'train.json')
    assert z['steps']==batches(k,1887,steps=144,batch=16)
    check(z['steps'],z['stats'],doc['common'],doc,a.peak)
    return p,rec
if __name__=='__main__':run(int(sys.argv[1]))

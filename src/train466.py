"""Matched off-policy adaptation for an independently pretrained Mistral model."""
from board466 import ROOT,OUT,load,sha,read,write,SEEDS,tok
from contextbank import records,DATA
from schoollm import tokenize,batches,verify,teach,save
from types import SimpleNamespace as NS
import math,sys,os
def files():
    return [ROOT/'src'/(n+'.py')for n in ('train466','board466','contextbank','refresh','school','schoollm','lmcore')]+[
        ROOT/'notes/466_replication.md',ROOT/'notes/466_pre.md',ROOT/'env/zd.json']
def name(v,k):return f'adapt466_zd_{v}_{k}'
def params(v,k):
    assert v in ('D','M')and k in SEEDS
    return NS(model='zd',v=v,k=k,steps=144,batch=16,rank=8,peak=1e-4)
def corpus(tr):
    D=tokenize(tr,records('D'));M=tokenize(tr,records('M'))
    assert len(D)==len(M)==2271 and [(u,y)for u,q,y in D]==[(u,y)for u,q,y in M]
    assert all(len(m[1])>len(d[1])for d,m in zip(D,M))
    return {'D':D,'M':M}
def prep():
    tr=tok('zd')
    data=corpus(tr)
    print('token input, output, max combined')
    for v,t in data.items():print(v,sum(len(q)for u,q,y in t),sum(len(y)for u,q,y in t),max(len(q)+len(y)for u,q,y in t))
    label=load()['labels']['zd']
    print('labels',label,tr(label,add_special_tokens=False).input_ids)
def run(v,k):
    import torch
    from lmcore import Reader,make_run,meta,now
    torch.backends.cuda.enable_cudnn_sdp(False);torch.set_num_threads(3)
    a=params(v,k);start=now();label=load()['labels']['zd']
    dst=make_run(name(v,k),a,files())
    r=Reader(a.model,a.k,dst,labels=tuple(label),target='full',rank=a.rank,lr=a.peak)
    assert r.net.get_base_model().model is r.decoder
    r.reset()
    data=corpus(r.tok)[v]
    steps=batches(k,len(data),steps=a.steps,batch=a.batch)
    receipt=dict(job=os.environ['SLURM_JOB_ID'],dataset=sha(DATA),setup=now()-start,begin=verify(r,data))
    trace=teach(r,data,steps,a.peak)
    receipt.update(end=verify(r,data),adapter=save(r,dst/'adapter.safetensors'),trace=write(dst/'train.json',dict(steps=steps,stats=trace)),
      seconds=now()-start,peak=torch.cuda.max_memory_allocated()/2**20)
    meta(dst/'complete.json',receipt)
    print('trained',receipt)
def verify_run(v,k,job,replay=False):
    from schoollm import adjust
    a=params(v,k);p=ROOT/'runs'/(name(v,k)+'_'+job)
    rec=read(p/'complete.json');env=read(p/'environment.json')
    assert rec['job']==job and rec['dataset']==sha(DATA) and max(rec['begin'],rec['end'])<.025
    assert read(p/'args.json')==vars(a) and env['seed']==k and env['rank']==8 and env['target']=='full'
    assert env['model']==read(ROOT/'env/zd.json')
    assert rec['adapter']==sha(p/'adapter.safetensors')and rec['trace']==sha(p/'train.json')
    pins=read(p/'hashes.json')
    assert pins=={q.name:sha(q) for q in files()} and all(sha(p/'code'/q)==z for q,z in pins.items())
    z=read(p/'train.json')
    assert z['steps']==batches(k,2271,steps=144,batch=16) and len(z['stats'])==144
    if replay:
        data=corpus(tok('zd'))[v]
        for j,(ids,t)in enumerate(zip(z['steps'],z['stats'])):
            assert t['lr']==adjust(j,len(z['stats']),a.peak)and math.isfinite(t['grad'])and 0<t['loss']<100
            assert t['input']==sum(len(data[i][1])for i in ids)and t['output']==sum(len(data[i][2])for i in ids)
    return p,rec
if __name__=='__main__':
    if sys.argv[1]=='prepare':prep()
    else:run(sys.argv[1],int(sys.argv[2]))

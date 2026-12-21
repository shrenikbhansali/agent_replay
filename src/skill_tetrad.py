"""Pilot. Weight updates on replay-supported paired choices."""
from skill_cross import *
from skill_learn import get_reader,verify_zero,inputs,grid,staff,make_run,now,meta
import argparse
import torch
from torch.nn import functional as F

def update(r,text,mode,batch=8):
    def risk(z,unused):
        odds=(z[:,1]-z[:,0]).reshape(-1,2,2)
        d=odds[:,:,0]-odds[:,:,1]
        return F.softplus(-d if mode=='separate'else -d.sum(1)).mean()
    B=4*batch
    assert len(text)%B==0
    vals=[r.step(r.encode(text[j:j+B]),None,extra=risk)for j in range(0,len(text),B)]
    v=torch.stack(vals)
    assert torch.isfinite(v).all()
    return v.cpu().tolist()

def trial(a):
    tt=now()
    f=logname(a.n,a.seed,a.model)
    d=make_run(f'skills_x{a.n}_{a.model}_{a.seed}_{a.mode}',a,staff()+[__file__,ROOT/'src/skill_cross.py',
        f,VOC,ROOT/'notes/230_swap_pre.md'])
    trace=read_traces(d/'code'/f.name)
    examples=squares(trace,a.mode,a.seed)
    assert examples
    txt=inputs(vocab)
    r=get_reader(a.model,a.seed,d)
    zero,gap=verify_zero(r,txt,a.model)
    np.save(d/'zero.npy',zero)
    start=now()
    text=train_inputs(examples,txt,a.seed)
    learning=update(r,text,a.mode)
    assert r.counts['steps']==40
    out=grid(r,txt)
    np.save(d/'step40.npy',out)
    meta(d/'learning.json',learning)
    size=r.save(d/'adapter')
    meta(d/'complete.json',dict(model=a.model,mode=a.mode,n=a.n,seed=a.seed,log=sha(f),steps=40,batch=8,lr=r.lr,
         n_squares=len(examples),n_traces=len(trace),train=ghash(json.dumps(text)),time=now()-tt,counts=r.counts,
         zero=sha(d/'zero.npy'),gap=gap,size=size,score=sha(d/'step40.npy'),adapter=sha(d/'adapter/adapter_model.safetensors'),
         peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print('completed',d.name,len(examples),now()-tt,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['olmo1','olmo7','olmo13'])
    p.add_argument('mode',choices=cross_modes)
    p.add_argument('--n',type=int,default=512)
    p.add_argument('--seed',type=int,default=228)
    trial(p.parse_args())


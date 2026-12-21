"""Fit one OLMo adapter from a counterfactual correction profile. Only public menus and accepted plans."""
import torch,argparse
import torch.nn.functional as F
from lmcore import meta,now,make_run
from skill_prior import get_reader
from profile_io import ROOT,OUT,sha,read,AREACODES,load,ingredients,stem,input_paths,NOTE,SAVE
from graph_train import prepare,evaluate
import numpy as np
LOSSES=['draw','step','corrected','ce','bound1','relative']
def gap(logits):
    seq=(logits[:,1]-logits[:,0]).reshape(-1,2)
    return seq[:,1]-seq[:,0]
def criterion(method,z,y,params,tau=.3):
    d=gap(z)
    anchor,lp,lc,scale,corrected=params.T
    delta=d-anchor
    if method=='ce':return F.cross_entropy(z,y)
    if method=='draw':return F.softplus(.5+d).mean()
    if method=='corrected':return F.softplus(delta+corrected).mean()
    if method=='relative':return F.softplus(delta).mean()
    if method in ('step','bound1'):
        # Only step has the two-sided upper guarantee.
        fac=(2. if method=='step'else 1.)/tau
        return (scale*torch.logaddexp(lc,lp+delta*fac)).mean()/fac
    raise ValueError(method)
def practice(r,method,items,batches,device='cuda'):
    tick=now()
    labels=torch.tensor([1,0]*(len(items[0])//2),device=device)
    params=torch.tensor([b['params']for b in batches],device=device,dtype=torch.float32)
    costs=[]
    with torch.no_grad():
        r.net.eval()
        z=gap(r.logits(r.encode(items[0])))
        mae=float(torch.abs(z-params[0,:,0]).mean())
        print('initial discrepancy',round(mae,5),flush=True)
    for j,(txt,b)in enumerate(zip(items,batches)):
        batch=r.encode(txt)
        def loss(z,y):return criterion(method,z,y,params[j],b['tau'])
        u=r.step(batch,labels,loss)
        costs.append(u)
        if (j+1)%16==0:print('update',j+1,u.tolist(),round(time_since(tick),2),int(torch.cuda.max_memory_allocated()/2**20),flush=True)
    hist=torch.stack(costs).cpu().numpy()
    assert np.isfinite(hist).all()and np.mean(hist[:,1]>0)>=.95
    return hist,mae
def time_since(t):return now()-t
def run(a):
    tic=now();label=stem(a)
    log,bank=ingredients(a)
    out=make_run('g283_'+label,a,[NOTE,*[ROOT/'src'/f'{p}.py'for p in SAVE]])
    area=AREACODES[a.area];bs=load(area)
    r=get_reader(a.model,a.seed,out,lr=a.lr)
    initial=[v.detach().clone()for v in r.params]
    seq,diff=prepare(a,r,bank,log,bs)
    print('ready',label,len(seq),round(now()-tic,2),flush=True)
    if a.checkpoint:r.net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    losses,mae=practice(r,a.loss,seq,log['batches'])
    assert r.counts['train']>0 and r.counts['steps']==96
    if a.checkpoint:r.net.gradient_checkpointing_disable()
    r.net.eval()
    l2=float(torch.stack([(v.detach()-a0).square().sum()for v,a0 in zip(r.params,initial)]).sum().sqrt())
    assert l2>0 and np.isfinite(l2)
    r.save(out/'adapter')
    np.save(out/'loss.npy',losses)
    print('updated',label,round(l2,4),round(now()-tic,2),flush=True)
    keys=[k for k in bs if k[0]=='dev'or k[1]in bank]
    assert len(keys)==len(bank)+sum(k[0]=='dev'for k in bs)
    vals,names=evaluate(a,r,bs,keys)
    np.save(out/'scores.npy',vals)
    meta(out/'done.json',dict(label=label,keys=keys,shapes=names,readout=diff,l2=l2,counts=r.counts,initial_mae=mae,
        files={f.name:sha(f)for f in input_paths(a)},scores=sha(out/'scores.npy'),trace=sha(out/'loss.npy'),
        adapter=sha(out/'adapter'/'adapter_model.safetensors'),wall=now()-tic,peak=torch.cuda.max_memory_allocated()/2**20))
    print('complete',label,len(vals),r.counts,round(now()-tic,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['olmo1','olmo7'])
    p.add_argument('area',choices=AREACODES)
    p.add_argument('config',choices=['none','shared','memory','both','wide'])
    p.add_argument('loss',choices=LOSSES)
    p.add_argument('tag')
    p.add_argument('--seed',type=int,default=279)
    p.add_argument('--lr',type=float,default=3e-5)
    p.add_argument('--batch',type=int,default=80)
    p.add_argument('--checkpoint',action='store_true')
    run(p.parse_args())


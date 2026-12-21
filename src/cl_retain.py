"""Matched O-LoRA and I-LoRA mechanism adaptations for study 126 (see protocol for deviations)."""
from cl_delta import *
from cl_delta_train import Pack,evaluate
from cl_address import find,load
from lmcore import Reader,make_run,meta,now,seed_all
import torch
from torch.nn import functional as F
from copy import deepcopy
from contextlib import contextmanager
from safetensors.torch import save_file
from reload import restore
import argparse

METHODS=('fresh','orth','orth_rep','ema','ema_half','half')
@contextmanager
def exchange(r,other):
    with torch.no_grad():
        old=[p.detach().clone()for p in r.params]
        for p,v in zip(r.params,other):p.copy_(v)
    try:yield
    finally:
        with torch.no_grad():
            for p,v in zip(r.params,old):p.copy_(v)
@torch.no_grad()
def parallel(r):
    seed_all(r.seed+67791)
    old=list(r.params)
    r.net.add_adapter('nextstep',deepcopy(r.net.peft_config['default']))
    print('fresh before PEFT upcast',dict(Counter(str(p.dtype)for n,p in r.net.named_parameters()if '.nextstep.'in n)))
    r.net.base_model._cast_adapter_dtype(adapter_name='nextstep',autocast_adapter_dtype=True)
    r.net.base_model.set_adapter(['default','nextstep'])
    for name,p in r.net.named_parameters():
        p.requires_grad_('.nextstep.'in name)
    r.params=[p for p in r.net.parameters()if p.requires_grad]
    print('fresh',len(old),len(r.params),dict(Counter(str(p.dtype) for p in r.params)))
    assert len(old)==len(r.params) and all(p.dtype==torch.float32 for p in r.params)
    assert all(not p.requires_grad for p in old)
    r.initial=[p.detach().clone()for p in r.params]
    terms=[]
    for m in r.net.modules():
        if not hasattr(m,'lora_A')or not hasattr(m,'lora_B'):continue
        assert m.scaling['default']==m.scaling['nextstep']==2.
        assert list(m.active_adapters)==['default','nextstep']
        assert m.lora_B['nextstep'].weight.count_nonzero().item()==0
        terms.append((m.lora_A['default'].weight,m.lora_A['nextstep'].weight))
    assert 2*len(terms)==len(old)
    return terms

def penalty(terms):
    return torch.stack([(u@v.T).abs().sum() for u,v in terms]).sum()
def forward(r,ids,last):
    outputs=r.decoder(input_ids=ids,use_cache=False,return_dict=True,output_hidden_states=True)
    z=outputs.last_hidden_state[torch.arange(len(last),device=last.device),last].float()
    return F.linear(z,r.weights),outputs.hidden_states
def step(r,x,y,method,replay,teacher,terms):
    r.net.train()
    r.opt.zero_grad(set_to_none=True)
    penalty_value=torch.zeros((),device='cuda')
    if method in ('ema','ema_half'):
        ids,last,cnt=x
        r.counts['train']+=cnt;r.counts['train_padded']+=ids.numel()
        assert len(y)==B+replay and replay
        h=ids[B:];end=last[B:]
        with exchange(r,teacher),torch.no_grad():
            _,target=forward(r,h,end)
        z,states=forward(r,ids,last)
        mask=torch.arange(h.shape[1],device=h.device)[None,:]<=end[:,None]
        hid=[]
        assert len(states)==len(target)
        for stu,tea in zip(states,target):
            err=tea.float()-stu[B:].float()
            if method=='ema_half':err=err.clamp_min(0.)
            hid.append((err.square().mean(-1)*mask).sum()/mask.sum())
        penalty_value=torch.stack(hid).mean()
    else:
        z=r.logits(x,'train')
        if method.startswith('orth'):penalty_value=.5*penalty(terms)
    ce=F.cross_entropy(z,y,reduction='none')
    ce_full=(ce[:B].mean()+ce[B:].mean())/2 if method in ('ema_half','half')else ce.mean()
    loss=ce_full+penalty_value
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(r.params,1.,error_if_nonfinite=True)
    r.opt.step()
    if teacher is not None:
        with torch.no_grad():
            torch._foreach_lerp_(teacher,[p.detach()for p in r.params],.75)
    r.counts['steps']+=1
    return torch.stack([ce_full.detach(),penalty_value.detach(),norm.detach(),ce[:B].mean().detach(),
        ce[B:].mean().detach()if replay else ce_full.detach()*0])

def experiment(args):
    start=now()
    method=args.method
    replay=0 if method in ('orth','fresh')else 2
    name=f'retain_{args.ds}_{args.model}_{args.seed}_{method}_{replay}'
    out=make_run(name,args,[__file__,ROOT/'src/reload.py',ROOT/'src/cl_delta.py',ROOT/'src/cl_delta_train.py',
                ROOT/'src/cl_address.py',ROOT/'src/routes.py',ROOT/'notes/126_lora_pre.md'])
    prev=find(args.ds,args.model,args.seed)
    d0=load(prev/'complete.json')
    assert d0['adapter']==sha(prev/'adapter/adapter_model.safetensors')
    assert all(sha(out/'code'/p)==sha(prev/'code'/p)for p in ('lmcore.py','cl_delta.py','cl_delta_train.py'))
    r=Reader(args.model,args.seed,out,labels=[' A',' B',' C'],target='all',rank=8,lr=1e-4)
    restore(r,prev,as_initial=True)
    terms=parallel(r) if method.startswith('orth')or method=='fresh' else []
    r.reset()
    d=dict(model=args.model,dataset=args.ds,seed=args.seed,plan=method,replay=replay,eval={},
           parent=prev.name,parent_hash=sha(prev/'complete.json'),device=r.device)
    d['extra_parameters']=sum(p.numel() for p in r.params) if terms else 0
    teacher=[v.clone()for v in r.initial] if method in ('ema','ema_half')else None
    train=Pack(r,stream(args.ds,args.seed,'other',replay),B+replay)
    d['train']=train.describe()
    assert d['train']==load(find(args.ds,args.model,args.seed,'other',replay)/'complete.json')['train']
    ev={s:Pack(r,probes(args.ds,args.seed,s)) for s in COHORTS}
    d['test']={k:v.describe() for k,v in ev.items()}
    assert d['test']==d0['test']
    r.net.eval()
    with torch.no_grad():
        z=r.logits(next(ev['old'].batches())[0]).cpu().numpy()
    with np.load(prev/f'probe_{N}_old.npz') as p:zz=p['logits'].reshape(-1,3)[:len(z)]
    d['reloaded_max']=float(abs(z-zz).max())
    print('reload',d['reloaded_max'],method,d['train'])
    assert d['reloaded_max']<.25 and (z.argmax(1)==zz.argmax(1)).mean()>=.96875
    def assess(s):
        t=now()
        line={}
        for k,p in ev.items():
            z,g,score=evaluate(r,p)
            f=out/f'probe_{s}_{k}.npz'
            np.savez(f,ids=[v[2]for v in p.rows[::5]],logits=z,gold=g)
            line[k]=dict(sha=sha(f),score=score)
            print('step',s,k,score,now()-start)
        line['time']=now()-t
        meta(out/f'step_{s}.json',line)
        d['eval'][str(s)]=line
    start_train=now();duration=0.;stats=[]
    for i,(x,y)in enumerate(train.batches(),1):
        stats.append(step(r,x,y,method,replay,teacher,terms))
        if i==1 or i%128==0:print('train',i,torch.stack(stats[-128:]).mean(0).cpu().tolist(),round(now()-start,2))
        if i in (N//2,N):
            duration+=now()-start_train
            assess(i);start_train=now()
    assert i==N
    curve=torch.stack(stats).cpu().numpy()
    assert np.isfinite(curve).all()
    np.save(out/'curve.npy',curve)
    save_file({n:p.detach().cpu().contiguous()for n,p in r.net.named_parameters() if p.requires_grad},str(out/'updated.safetensors'))
    if teacher is not None:
        d['ema_extra_tokens']=sum(int(x[1][B:].sum())+replay for x,y in train.batches())
        with exchange(r,teacher):
            assess('slow')
            save_file({n:p.detach().cpu().contiguous()for n,p in r.net.named_parameters() if p.requires_grad},str(out/'slow.safetensors'))
        d['slow']=sha(out/'slow.safetensors')
    d.update(curve=sha(out/'curve.npy'),state_sha=sha(out/'updated.safetensors'),
        train_s=duration,total_s=now()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,counts=r.counts)
    meta(out/'complete.json',d)
    print('complete',out.name,d['total_s'],d['train_s'],r.counts)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds');p.add_argument('model');p.add_argument('seed',type=int)
    p.add_argument('method',choices=METHODS)
    experiment(p.parse_args())


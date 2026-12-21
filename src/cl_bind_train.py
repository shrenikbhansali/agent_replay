"""Two positions of a single LLM prefill. The application record never enters the model."""
from cl_bind import *
from cl_address import find,load,softmax
from cl_retain import parallel
from lmcore import make_run,Reader,meta,now
from reload import restore
from safetensors.torch import save_file
import torch
from torch.nn import functional as F
import argparse

class LogPack:
    def __init__(self,r,rows,batch=64):
        toks=[];idx=[];pay=[]
        # Parse text, ignore provenance/metadata. At training, the only target is one observed action.
        prefix,suffix,values=zip(*(render(x[0])for x in rows))
        pre=r.tok(list(prefix),padding=False,add_special_tokens=False,return_attention_mask=False).input_ids
        end=r.tok(list(suffix),padding=False,add_special_tokens=False,return_attention_mask=False).input_ids
        for i,(a,b) in enumerate(zip(pre,end)):
            toks.append(a+b)
            idx.append(len(a)-1)
            if i%512==0:
                assert r.tok.decode(toks[-1],clean_up_tokenization_spaces=False)==prefix[i]+suffix[i]
        self.width=np.array(list(map(len,toks)))
        assert min(idx)>0 and np.all(self.width>np.asarray(idx)+1)
        assert max(self.width)<r.net.config.max_position_embeddings
        self.rows=rows;self.batch=batch
        data=np.full((len(toks),8*((int(self.width.max())+7)//8)),r.tok.pad_token_id,dtype=np.int64)
        for i,t in enumerate(toks):data[i,:len(t)]=t
        self.x=torch.tensor(data,device='cuda')
        self.first=torch.tensor(idx,dtype=torch.long,device='cuda')
        self.last=torch.tensor(self.width-1,dtype=torch.long,device='cuda')
        self.y=torch.tensor([x[1]for x in rows],dtype=torch.long,device='cuda')
        self.payload=torch.tensor(values,dtype=torch.long,device='cuda')
        assert ((self.payload.min(-1).values==-1)==(self.payload.max(-1).values==-1)).all()
    def describe(self):
        return dict(rows=len(self.rows),tokens=int(self.width.sum()),max_length=int(self.width.max()),batch=self.batch,
                    fp=fp(self.rows),encoded=hashlib.sha256(self.x.cpu().numpy().tobytes()).hexdigest())
    def batches(self):
        for j in range(0,len(self.rows),self.batch):
            s=slice(j,j+self.batch)
            width=self.width[s]
            yield (self.x[s,:8*((width.max()+7)//8)],self.first[s],self.last[s],int(width.sum())),self.payload[s],self.y[s]

def bind_forward(r,batch,part):
    tokens,first,last,count=batch
    r.counts[part]+=count
    r.counts[part+'_padded']+=tokens.numel()
    r._write_mask=(torch.arange(tokens.shape[1],device=tokens.device)[None,:]>first[:,None]).unsqueeze(-1)
    h=r.decoder(input_ids=tokens,use_cache=False,return_dict=True).last_hidden_state
    batchidx=torch.arange(len(h),device=h.device)
    return F.linear(h[batchidx,first].float(),r.weights[3:]),F.linear(h[batchidx,last].float(),r.weights[:3])

def loss_scores(z,d,values,y):
    w=F.log_softmax(z,dim=-1)
    p=F.log_softmax(d,dim=-1)
    l=p.gather(1,y[:,None])
    choices=w[:,1:].masked_fill(values!=y[:,None],-torch.inf)
    logsum=torch.logsumexp(torch.cat([w[:,:1]+l,choices],dim=1),dim=1)
    return -torch.where(values[:,0]<0,l[:,0],logsum)

def apply_gate(r):
    def mask(m,x,h):
        assert h.ndim==3 and h.shape[:2]==r._write_mask.shape[:2]
        return h*r._write_mask
    hooks=[]
    for mod in r.net.modules():
        if hasattr(mod,'lora_B')and 'nextstep'in mod.lora_B:
            hooks.append(mod.lora_B['nextstep'].register_forward_hook(mask))
    assert len(hooks)==len(r.params)//2
    return hooks

@torch.inference_mode()
def evaluate(r,pack):
    r.net.eval()
    az=[];ad=[]
    for x,_,_ in pack.batches():
        z,d=bind_forward(r,x,'eval')
        az.append(z);ad.append(d)
    z=torch.cat(az).cpu().numpy().reshape(-1,5,5)
    d=torch.cat(ad).cpu().numpy().reshape(-1,5,3)
    val=pack.payload.cpu().numpy().reshape(-1,5,4)
    gold=pack.y.cpu().numpy().reshape(-1,5)
    assert np.isfinite(z).all()and np.isfinite(d).all()
    assert np.array_equal(z[:,1],z[:,2]) and np.array_equal(d[:,1],d[:,2]),(abs(z[:,1]-z[:,2]).max(),abs(d[:,1]-d[:,2]).max())
    modes=scores(softmax(z),softmax(d),val)
    result={k:metrics(a,gold)for k,a in modes.items()}
    assert abs(modes['primary'].sum(-1)-1).max()<1e-5
    return dict(logits=modes['primary'],z=z,d=d,values=val,gold=gold),result

def run(args):
    start=now()
    name=f'bind_{args.ds}_{args.model}_{args.seed}_{args.plan}_{args.replay}'
    out=make_run(name,args,[__file__,ROOT/'src/cl_bind.py', ROOT/'src/cl_address.py',ROOT/'src/cl_retain.py',
        ROOT/'src/cl_delta_train.py',ROOT/'src/reload.py',ROOT/'src/cl_delta.py',ROOT/'src/routes.py',
        ROOT/'notes/127_bind_pre.md'])
    source=args.plan=='warm'
    r=Reader(args.model,args.seed,out,labels=TOKENS,target='all',rank=8,lr=1e-4)
    stats=dict(dataset=args.ds,model=args.model,seed=args.seed,plan=args.plan,replay=args.replay,eval={},device=r.device)
    if not source:
        prev=find(args.ds,args.model,args.seed,prefix='bind')
        warm=load(prev/'complete.json')
        assert warm['adapter']==sha(prev/'adapter/adapter_model.safetensors')
        assert all(sha(prev/'code'/p)==sha(out/'code'/p)for p in ('cl_bind.py','lmcore.py','cl_delta.py'))
        stats.update(parent=prev.name,parent_hash=sha(prev/'complete.json'))
        restore(r,prev,as_initial=True)
        if args.plan in ('all','suffix'):
            terms=parallel(r)
            if args.plan=='suffix':hooks=apply_gate(r)
    else:assert not args.replay
    r.reset()
    rows=stream(args.ds,args.seed,'warm'if source else 'other',args.replay)
    tr=LogPack(r,rows,B+args.replay)
    ev={c:LogPack(r,probes(args.ds,args.seed,c),batch=65)for c in COHORTS}
    stats['train']=tr.describe();stats['test']={k:v.describe()for k,v in ev.items()}
    ref=load(find(args.ds,args.model,args.seed,'warm'if source else'other',args.replay)/'complete.json')
    assert ref['train']['fp']==stats['train']['fp']
    assert all(ref['test'][c]['fp']==stats['test'][c]['fp']for c in COHORTS)
    print('training',stats['train'])
    with torch.no_grad():
        r.net.eval()
        x,v,y=next(tr.batches())
        z,d=bind_forward(r,x,'eval')
        direct=marginal(softmax(z.cpu().numpy()),softmax(d.cpu().numpy()),v.cpu().numpy())
        gap=abs(direct[np.arange(len(y)),y.cpu().numpy()]-torch.exp(-loss_scores(z,d,v,y)).cpu().numpy()).max()
        assert gap<1e-5
        stats['loss_check']=float(gap)
        if not source:
            assert stats['test']==warm['test']
            z,d=bind_forward(r,next(ev['old'].batches())[0],'eval')
            with np.load(prev/f'probe_{N}_old.npz')as pack:
                reload=max(float(abs(v.cpu().numpy()-pack[k].reshape(-1,v.shape[1])[:len(v)]).max())for k,v in [('z',z),('d',d)])
            stats['reload']=reload
            assert reload<.3,reload
            print('parent reload',reload)
    def check(s):
        t=now();line={}
        for k,p in ev.items():
            vals,scores_=evaluate(r,p)
            path=out/f'probe_{s}_{k}.npz'
            np.savez(path,**vals,ids=[v[2]for v in p.rows[::5]])
            line[k]=dict(sha=sha(path),score=scores_['primary'],hard=scores_['hard'],fallback=scores_['fallback'])
            if not source:
                with np.load(prev/f'probe_{N}_{k}.npz')as data:
                    assert np.array_equal(data['values'],vals['values'])
                    old=data['z'];cur=vals['z']
                line[k]['max_z']=float(abs(old-cur).max())
                line[k]['changed_z']=int((cur.argmax(-1)!=old.argmax(-1)).sum())
                if args.plan=='suffix':assert line[k]['max_z']<=max(stats['reload']+.01,.3),line[k]
            print('probe',s,k,line[k]['score'],'diff',line[k].get('max_z'),line[k].get('changed_z'),round(now()-start,2))
        line['seconds']=now()-t
        stats['eval'][str(s)]=line
        meta(out/f'step_{s}.json',line)
    train_s=0.;log=[];t=now()
    for i,(x,v,y) in enumerate(tr.batches(),1):
        r.net.train()
        r.opt.zero_grad(set_to_none=True)
        z,d=bind_forward(r,x,'train')
        loss=loss_scores(z,d,v,y).mean()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(r.params,1.,error_if_nonfinite=True)
        r.opt.step();r.counts['steps']+=1
        log.append(torch.stack([loss.detach(),norm.detach()]))
        if i==1 or i%128==0:print('step',i,torch.stack(log[-128:]).mean(0).cpu().tolist(),now()-start)
        if i in (N//2,N):
            train_s+=now()-t;check(i);t=now()
    assert i==N
    curve=torch.stack(log).cpu().numpy()
    assert np.isfinite(curve).all()
    np.save(out/'curve.npy',curve)
    if source:
        r.save(out/'adapter')
        stats['adapter']=sha(out/'adapter/adapter_model.safetensors')
    else:
        save_file({k:p.detach().contiguous().cpu()for k,p in r.net.named_parameters()if p.requires_grad},str(out/'updated.safetensors'))
        stats['adapter']=sha(out/'updated.safetensors')
    stats.update(train_s=train_s,total_s=now()-start,curve=sha(out/'curve.npy'),peak_mib=torch.cuda.max_memory_allocated()/2**20,counts=r.counts)
    meta(out/'complete.json',stats)
    print('complete',name,stats['total_s'],stats['train_s'],stats['counts'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds',choices=DSETS);p.add_argument('model');p.add_argument('seed',type=int)
    p.add_argument('plan',choices=['warm','suffix','all','continue']);p.add_argument('replay',type=int,default=0,nargs='?')
    run(p.parse_args())


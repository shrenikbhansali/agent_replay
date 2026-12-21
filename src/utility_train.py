"""Tied scalar utilities, one tolerance per protocol, likelihood of both comparison orders."""
import argparse,hashlib,json,random,math
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from lmcore import ROOT,Reader,make_run,meta,now
import judgment_data as jd
import route_train as tr
import rubric_train as rt


class Utility(torch.nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.fc=torch.nn.Linear(dim,2,bias=False,device='cuda',dtype=torch.float32)
        self.margin=torch.nn.Parameter(torch.tensor([0.,-.65],device='cuda',dtype=torch.float32))
        torch.nn.init.normal_(self.fc.weight,mean=0.,std=.25/math.sqrt(dim))

    def forward(self,h):
        utility=self.fc(F.layer_norm(h,(h.shape[-1],))).reshape(-1,2,2)
        delta=utility[:,1]-utility[:,0]
        b=F.softplus(self.margin)[None,:]+.01
        # Log probabilities of first better, inconclusive, second better.
        # sigmoid(b-d) - sigmoid(-b-d) = sigmoid(b-d) sigmoid(b+d) (1-exp(-2b)).
        l=F.logsigmoid(-b-delta)
        r=F.logsigmoid(-b+delta)
        m=F.logsigmoid(b-delta)+F.logsigmoid(b+delta)+torch.log(-torch.expm1(-2*b))
        return torch.stack((l,m,r),dim=-1)


def encode(reader,split):
    rows=jd.load_inputs(split)
    te=['Evaluate the helpfulness of the answer.\nUser:\n'+x['prompt']+'\nAnswer:\n'+x[k]+'\nQuality:'
           for x in rows for k in ('first','second')]
    seq=[]
    for j in range(0,len(te),128):
        seq+=reader.tok(te[j:j+128],add_special_tokens=False,verbose=False,return_attention_mask=False).input_ids
    cap=reader.net.config.max_position_embeddings
    sizes=np.asarray(list(map(len,seq))).reshape(-1,2)
    assert sizes.max()<=cap
    return seq,sizes.max(1).tolist(),dict(count=len(rows),max_before=int(sizes.max()),clipped=0,
              context=cap,total_tokens=int(sizes.sum()),digest=jd.rd.digest(jd.DATA/split/'inputs.jsonl.gz'))


def groups(lengths,seed=None,batch=32):
    order=sorted(range(len(lengths)),key=lengths.__getitem__)
    rng=random.Random(5863+(seed or 0))
    if seed is not None:
        for i in range(0,len(order),batch*4):
            v=order[i:i+batch*4]
            rng.shuffle(v)
            order[i:i+len(v)]=v
    batches=[order[i:i+batch] for i in range(0,len(order),batch)]
    if seed is not None:rng.shuffle(batches)
    assert sorted(sum(batches,[]))==list(range(len(lengths)))
    return batches


def micro(ix,lengths,cap):
    ids=sorted(ix,key=lengths.__getitem__)
    b=[]
    for i in ids:
        if b and 2*(len(b)+1)*((lengths[i]+7)//8*8)>cap:
            yield b
            b=[]
        b.append(i)
    if b:yield b


def output(reader,head,seq,ix,part):
    ids=[2*i+j for i in ix for j in (0,1)]
    inputs=rt.tensor(seq,ids,reader.tok.pad_token_id)
    return head(reader.hidden(inputs,part))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('seed',type=int)
    p.add_argument('mode',choices=['one','ipw','mixed','paired'])
    p.add_argument('--tokens',type=int,default=8192)
    p.add_argument('--bs',type=int,default=32)
    p.add_argument('--lr',type=float,default=5e-5)
    p.add_argument('--readout-lr',type=float,default=3e-4)
    args=p.parse_args()
    start=now()
    out=make_run(f'utility_{args.model}_{args.seed}_{args.mode}',args,[__file__,jd.__file__,rt.__file__,tr.__file__,
                     ROOT/'src/routes.py',ROOT/'src/rubric_data.py'])
    reader=Reader(args.model,args.seed,out,lr=args.lr)
    reader.reset()
    head=Utility(int(reader.net.config.hidden_size))
    hh=torch.randn((8,reader.net.config.hidden_size),device='cuda')
    with torch.no_grad():
        assert torch.allclose(head(hh).exp().sum(2),torch.ones(4,2,device='cuda'),atol=1e-6)
        assert torch.allclose(head(hh),head(hh.reshape(4,2,-1).flip(1).reshape(8,-1)).flip(2),atol=1e-6)
    params=reader.params+list(head.parameters())
    reader.opt.add_param_group(dict(params=list(head.parameters()),lr=args.readout_lr,weight_decay=0.))
    seq,L,info=encode(reader,'train')
    batches=groups(L,args.seed,args.bs)
    partial=args.mode in ('one','ipw')
    target=jd.labels('train',args.seed if partial else None)['one' if partial else 'pair']
    info.update(train_digest=info['digest'],order_hash=hashlib.sha256(json.dumps(batches).encode()).hexdigest(),
                n_labels=len(target)*(1 if partial else 2),train_steps=len(batches),head_params=sum(p.numel() for p in head.parameters()),
                head='last state, layer norm, two linear utility scores and learned cutpoints',
                label_order=['first','inconclusive','second'])
    meta(out/'training.json',info);print(info)
    y=torch.from_numpy(target).cuda()
    reader.net.train()
    st=now()
    curve=[]
    for step,block in enumerate(batches):
        reader.opt.zero_grad(set_to_none=True)
        progress=(step+1)/len(batches)
        factor=min(1.,progress/.06)*(.55+.45*math.cos(math.pi*max(0.,progress-.06)/.94))
        for g,val in zip(reader.opt.param_groups,(args.lr,args.readout_lr)):g['lr']=val*factor
        total=torch.zeros((),device='cuda')
        for ix in micro(block,L,args.tokens):
            pred=output(reader,head,seq,ix,'train')
            if args.mode=='one':
                loss=F.cross_entropy(pred[torch.arange(len(ix),device='cuda'),y[ix,0]],y[ix,1])
            else:loss=tr.objective(args.mode,pred.flatten(0,1),y[ix])
            loss=loss*(len(ix)/len(block))
            loss.backward()
            total+=loss.detach()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        reader.opt.step()
        reader.counts['steps']+=1
        curve.append(torch.stack((total,norm.detach())))
        if (step+1)%20==0:print('step',step+1,'loss',float(torch.stack(curve[-20:])[:,0].mean()),'seconds',round(now()-st,2))
    train_s=now()-st
    assert reader.counts['train']==info['total_tokens']
    np.savetxt(out/'learning.csv',torch.stack(curve).cpu().numpy(),delimiter=',',header='loss,gradient_norm')
    nbytes=reader.save(out/'adapter')
    save_file(head.state_dict(),str(out/'head.safetensors'))
    meta(out/'trained.json',dict(train_s=train_s,adapter_bytes=nbytes,head_bytes=(out/'head.safetensors').stat().st_size,
         threshold=(F.softplus(head.margin.detach())+.01).tolist(),**reader.counts))
    reader.net.eval();head.eval()
    evals={}
    for split in ('validation','development'):
        before=now()
        seq,L,counts=encode(reader,split)
        probs=torch.full((len(L),2,3),float('nan'),dtype=torch.float32,device='cuda')
        with torch.inference_mode():
            for ix in micro(range(len(L)),L,max(12288,args.tokens*2)):
                probs[ix]=output(reader,head,seq,ix,'eval').exp()
        probs=probs.cpu().numpy()
        assert np.isfinite(probs).all() and np.allclose(probs.sum(-1),1.,atol=1e-6)
        np.savez_compressed(out/f'{split}.npz',p=probs)
        evals[split]=dict(**counts,seconds=now()-before)
        print(split,evals[split])
    meta(out/'complete.json',dict(elapsed_s=now()-start,train_s=train_s,evals=evals,
                   peak=torch.cuda.max_memory_allocated(),counts=reader.counts))


if __name__=='__main__':main()

"""Fit human attribute ratings with identical input tokens, one observed axis vs all three."""
import argparse
import hashlib
import json
import random
import torch
import numpy as np
from torch.nn import functional as F
from safetensors.torch import save_file
from lmcore import Reader,ROOT,meta,make_run,now
import rubric_data as data


def encode(reader,rows):
    tok=reader.tok
    mx=int(reader.net.config.max_position_embeddings)
    seq=[]
    for i in range(0,len(rows),256):
        seq.extend(tok([data.text_input(x) for x in rows[i:i+256]],add_special_tokens=False,
                       return_attention_mask=False,verbose=False).input_ids)
    lengths=list(map(len,seq))
    return [s[-mx:] for s in seq],dict(n=len(rows),max_before=max(lengths),clipped=sum(L>mx for L in lengths),
                                        sum_before=sum(lengths),context=mx)


def bucket(seq,seed,max_tokens,bs):
    order=sorted(range(len(seq)),key=lambda i:len(seq[i]))
    if seed is not None:
        r=random.Random(8311*seed+93)
        for i in range(0,len(order),64):
            sl=order[i:i+64];r.shuffle(sl);order[i:i+64]=sl
    batches=[]
    for i in order:
        L=len(seq[i])
        if not batches or len(batches[-1])>=bs or (len(batches[-1])+1)*max(L,mx)>max_tokens:
            batches.append([]);mx=0
        batches[-1].append(i)
        mx=max(mx,L)
    if seed is not None:r.shuffle(batches)
    assert sorted(sum(batches,[]))==list(range(len(seq)))
    return batches


def tensor(seq,ids,pad):
    sizes=np.asarray([len(seq[i]) for i in ids])
    data=np.full((len(ids),((max(sizes)+7)//8)*8),pad,dtype=np.int64)
    for j,i in enumerate(ids):data[j,:sizes[j]]=seq[i]
    return torch.from_numpy(data).cuda(),torch.from_numpy(sizes-1).cuda(),int(sizes.sum())


def rating(reader,head,z,part):
    vec=reader.hidden(z,part)
    return head(F.layer_norm(vec,(vec.shape[-1],))).reshape(-1,3,5)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('seed',type=int)
    p.add_argument('mode',choices=['one','all'])
    p.add_argument('--tokens',type=int,default=6144)
    p.add_argument('--bs',type=int,default=16)
    p.add_argument('--lr',type=float,default=.0001)
    p.add_argument('--readout-lr',type=float,default=.0003)
    a=p.parse_args()
    start=now()
    out=make_run(f'rubric_{a.model}_{a.seed}_{a.mode}',a,[__file__,data.__file__])
    reader=Reader(a.model,a.seed,out,lr=a.lr)
    reader.reset()
    head=torch.nn.Linear(int(reader.net.config.hidden_size),15,device='cuda',dtype=torch.float32)
    params=reader.params+list(head.parameters())
    reader.opt.add_param_group(dict(params=list(head.parameters()),lr=a.readout_lr))
    pad=reader.tok.pad_token_id
    seq,info=encode(reader,data.load_inputs('train'))
    info['head_params']=sum(p.numel() for p in head.parameters())
    info['attribute_order']=data.ATTR
    info['readout']='shared last non-padding state, layer-normalized, linear head with 5 logits per attribute'
    info['train_input_hash']=data.digest(data.DATA/'train/inputs.jsonl.gz')
    batches=bucket(seq,a.seed,a.tokens,a.bs)
    info['order_hash']=hashlib.sha256(json.dumps(batches).encode()).hexdigest()
    labels=data.labels('train',seed=a.seed if a.mode=='one' else None)
    info['n_labels']=labels['y'].size
    info['train_steps']=len(batches)
    meta(out/'training.json',info)
    print(info)
    labels={k:torch.from_numpy(v).cuda() for k,v in labels.items()}
    rows=[]
    reader.net.train()
    st=now()
    for step,ix in enumerate(batches):
        reader.opt.zero_grad(set_to_none=True)
        b=tensor(seq,ix,pad)
        pred=rating(reader,head,b,'train')
        if a.mode=='one':pred=pred[torch.arange(len(ix),device='cuda'),labels['attr'][ix]]
        y=labels['y'][ix]
        loss=F.cross_entropy(pred.reshape(-1,5),y.flatten())
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        reader.opt.step()
        reader.counts['steps']+=1
        rows.append(torch.stack([loss.detach(),norm.detach()]))
        if (step+1)%100==0:print('step',step+1,'loss',float(torch.stack(rows[-100:])[:,0].mean()),'seconds',round(now()-st,2))
    train_s=now()-st
    np.savetxt(out/'learning.csv',torch.stack(rows).cpu().numpy(),delimiter=',',header='loss,gradient_norm')
    size=reader.save(out/'adapter')
    save_file(head.state_dict(),str(out/'head.safetensors'))
    meta(out/'trained.json',dict(train_s=train_s,adapter_bytes=size,head_bytes=(out/'head.safetensors').stat().st_size,
         **reader.counts))
    reader.net.eval();head.eval()
    meta_ev={}
    for split in ['validation','development']:
        before=now()
        seq,staging=encode(reader,data.load_inputs(split))
        batches=bucket(seq,None,max(8192,a.tokens*2),64)
        probs=torch.empty(len(seq),3,5,dtype=torch.float32,device='cuda')
        n0=reader.counts['eval']
        with torch.inference_mode():
            for ix in batches:probs[ix]=rating(reader,head,tensor(seq,ix,pad),'eval').softmax(-1)
        probs=probs.cpu().numpy()
        assert np.isfinite(probs).all() and np.allclose(probs.sum(-1),1.,atol=1e-6)
        np.savez_compressed(out/f'{split}.npz',p=probs)
        meta_ev[split]=dict(**staging,seconds=now()-before,tokens=reader.counts['eval']-n0,
                            digest=data.digest(data.DATA/split/'inputs.jsonl.gz'))
        print(split,meta_ev[split])
    meta(out/'complete.json',dict(elapsed_s=now()-start,train_s=train_s,evals=meta_ev,
                   peak=torch.cuda.max_memory_allocated(),counts=reader.counts))


if __name__=='__main__':main()

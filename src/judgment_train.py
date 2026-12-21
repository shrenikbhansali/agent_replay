"""Fit two classifications with a common encoder. No gold read on the evaluation cohorts."""
import argparse
import hashlib
import json
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
import judgment_data as jd
from lmcore import ROOT,Reader,make_run,meta,now
import rubric_train as rt
import route_train as tr


def encode(reader,rows):
    cap=reader.net.config.max_position_embeddings
    tok=reader.tok
    buf=[]
    for j in range(0,len(rows),128):
        buf+=tok([jd.text_input(x) for x in rows[j:j+128]],add_special_tokens=False,
                 return_attention_mask=False,verbose=False).input_ids
    L=list(map(len,buf))
    # Keep the request and both answers when over-length by removing the center of each long field.
    for i,n in enumerate(L):
        if n<=cap:continue
        x=dict(rows[i])
        for field in ['prompt','first','second']:
            a=tok.encode(x[field],add_special_tokens=False)
            if len(a)>(cap-256)//3:
                k=(cap-256)//6
                x[field]=tok.decode(a[:k])+' [...] '+tok.decode(a[-k:])
        buf[i]=tok.encode(jd.text_input(x),add_special_tokens=False)
        assert len(buf[i])<=cap
    return buf,dict(count=len(L),sum_before=sum(L),max_before=max(L),clipped=sum(n>cap for n in L),
                    context=cap,total_tokens=sum(map(len,buf)))


def predict_state(reader,head,z,part):
    vec=reader.hidden(z,part)
    return head(F.layer_norm(vec,(vec.shape[-1],))).reshape(-1,2,3)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('seed',type=int)
    p.add_argument('mode',choices=['one','ipw','mixed','paired'])
    p.add_argument('--tokens',type=int,default=6144)
    p.add_argument('--bs',type=int,default=12)
    p.add_argument('--lr',type=float,default=.0001)
    p.add_argument('--readout-lr',type=float,default=.0003)
    a=p.parse_args()
    start=now()
    out=make_run(f'judgment_{a.model}_{a.seed}_{a.mode}',a,
                [__file__,jd.__file__,rt.__file__,tr.__file__,ROOT/'src/rubric_data.py',ROOT/'src/routes.py'])
    reader=Reader(a.model,a.seed,out,lr=a.lr)
    reader.reset()
    head=torch.nn.Linear(int(reader.net.config.hidden_size),6,device='cuda',dtype=torch.float32)
    params=reader.params+list(head.parameters())
    reader.opt.add_param_group(dict(params=list(head.parameters()),lr=a.readout_lr))
    pad=reader.tok.pad_token_id
    seq,info=encode(reader,jd.load_inputs('train'))
    batches=rt.bucket(seq,a.seed,a.tokens,a.bs)
    partial=a.mode in ('one','ipw')
    target=jd.labels('train',a.seed if partial else None)['one' if partial else 'pair']
    info.update(train_digest=jd.rd.digest(jd.DATA/'train/inputs.jsonl.gz'),
                order_hash=hashlib.sha256(json.dumps(batches).encode()).hexdigest(),
                n_labels=len(target)*(1 if partial else 2),train_steps=len(batches),head_params=sum(p.numel() for p in head.parameters()),
                head='last state, layer norm, linear map to 2 x 3',label_order=['first','inconclusive','second'])
    meta(out/'training.json',info);print(info)
    y=torch.from_numpy(target).cuda()
    reader.net.train()
    st=now();curve=[]
    for step,ix in enumerate(batches):
        reader.opt.zero_grad(set_to_none=True)
        b=rt.tensor(seq,ix,pad)
        pred=predict_state(reader,head,b,'train')
        if a.mode=='one':
            loss=F.cross_entropy(pred[torch.arange(len(ix),device='cuda'),y[ix,0]],y[ix,1])
        else:loss=tr.objective(a.mode,pred.flatten(0,1),y[ix])
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        reader.opt.step()
        reader.counts['steps']+=1
        curve.append(torch.stack((loss.detach(),norm.detach())))
        if (step+1)%100==0:print('step',step+1,'loss',float(torch.stack(curve[-100:])[:,0].mean()),'seconds',round(now()-st,2))
    train_s=now()-st
    np.savetxt(out/'learning.csv',torch.stack(curve).cpu().numpy(),delimiter=',',header='loss,gradient_norm')
    size=reader.save(out/'adapter')
    save_file(head.state_dict(),str(out/'head.safetensors'))
    meta(out/'trained.json',dict(train_s=train_s,adapter_bytes=size,head_bytes=(out/'head.safetensors').stat().st_size,
         **reader.counts))
    reader.net.eval();head.eval()
    meta_ev={}
    for split in ('validation','development'):
        before=now()
        seq,counts=encode(reader,jd.load_inputs(split))
        batches=rt.bucket(seq,None,max(8192,a.tokens*2),48)
        probs=torch.empty(len(seq),2,3,dtype=torch.float32,device='cuda')
        with torch.inference_mode():
            for ix in batches:probs[ix]=predict_state(reader,head,rt.tensor(seq,ix,pad),'eval').softmax(-1)
        probs=probs.cpu().numpy()
        assert np.isfinite(probs).all() and np.allclose(probs.sum(-1),1.,atol=1e-6)
        np.savez_compressed(out/f'{split}.npz',p=probs)
        meta_ev[split]=dict(**counts,seconds=now()-before,digest=jd.rd.digest(jd.DATA/split/'inputs.jsonl.gz'))
        print(split,meta_ev[split])
    meta(out/'complete.json',dict(elapsed_s=now()-start,train_s=train_s,evals=meta_ev,
                   peak=torch.cuda.max_memory_allocated(),counts=reader.counts))


if __name__=='__main__':main()

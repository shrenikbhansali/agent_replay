"""Train on WMT22 severity only. A frozen working reference, never a change label oracle."""
import argparse,hashlib,json,math
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from lmcore import ROOT,Reader,make_run,meta,now
import wmt_data as wd
import rubric_train as rt
from utility_train import groups


def encode(reader,split):
    rows=wd.load_inputs(split)
    seq=[]
    for i in range(0,len(rows),128):
        seq+=reader.tok([wd.text_input(x) for x in rows[i:i+128]],add_special_tokens=False,
                    return_attention_mask=False,verbose=False).input_ids
    cap=reader.net.config.max_position_embeddings
    sizes=np.array(list(map(len,seq)))
    for i in np.where(sizes>cap)[0]:
        seq[i]=seq[i][:cap//2]+seq[i][-(cap-cap//2):]
    return seq,list(map(len,seq)),dict(n=len(rows),clipped=int((sizes>cap).sum()),max_before=int(sizes.max()),
                 context=cap,digest=wd.digest(wd.DATA/split/'inputs.jsonl.gz'),tokens=sum(map(len,seq)))


def micro(indices,lengths,cap):
    batch=[]
    for i in sorted(indices,key=lengths.__getitem__):
        if batch and (len(batch)+1)*((lengths[i]+7)//8*8)>cap:
            yield batch
            batch=[]
        batch.append(i)
    if batch:yield batch


def predictions(reader,head,seq,ix,part):
    batch=rt.tensor(seq,ix,reader.tok.pad_token_id)
    vec=reader.hidden(batch,part)
    return head(F.layer_norm(vec,(vec.shape[-1],)))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('seed',type=int)
    ap.add_argument('--tokens',type=int,default=8192)
    ap.add_argument('--bs',type=int,default=64)
    ap.add_argument('--lr',type=float,default=5e-5)
    ap.add_argument('--readout-lr',type=float,default=.0003)
    a=ap.parse_args()
    start=now()
    out=make_run(f'wmt_{a.model}_{a.seed}',a,[__file__,wd.__file__,rt.__file__,
             ROOT/'src/utility_train.py',ROOT/'src/rubric_data.py'])
    reader=Reader(a.model,a.seed,out,lr=a.lr)
    reader.reset()
    dim=int(reader.net.config.hidden_size)
    # Three disjoint states. Severity is a single categorical outcome per historical annotation.
    head=torch.nn.Linear(dim,3,device='cuda',dtype=torch.float32)
    torch.nn.init.normal_(head.weight,mean=0.,std=.25/math.sqrt(dim))
    params=reader.params+list(head.parameters())
    reader.opt.add_param_group(dict(params=list(head.parameters()),lr=a.readout_lr,weight_decay=0.))
    seq,L,info=encode(reader,'train')
    batches=groups(L,a.seed,a.bs)
    flags=wd.labels('train')['y']
    assert (flags[:,0]<=flags[:,1]).all() and len(L)==len(flags)
    target=torch.as_tensor(flags.sum(1),device='cuda',dtype=torch.long)
    info.update(order_hash=hashlib.sha256(json.dumps(batches).encode()).hexdigest(),train_steps=len(batches),
          n_labels=len(target),labels=['no tagged error','minor only','major or critical'],
          head_params=sum(p.numel() for p in head.parameters()))
    meta(out/'training.json',info);print(info)
    reader.net.train()
    st=now()
    curve=[]
    for step,block in enumerate(batches):
        progress=(step+1)/len(batches)
        factor=min(1.,progress/.06)*(.55+.45*math.cos(math.pi*max(0.,progress-.06)/.94))
        for g,val in zip(reader.opt.param_groups,(a.lr,a.readout_lr)):g['lr']=val*factor
        reader.opt.zero_grad(set_to_none=True)
        total=torch.zeros((),device='cuda')
        for ix in micro(block,L,a.tokens):
            pred=predictions(reader,head,seq,ix,'train')
            loss=F.cross_entropy(pred,target[ix],reduction='sum')/len(block)
            loss.backward()
            total+=loss.detach()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        reader.opt.step()
        reader.counts['steps']+=1
        curve.append(torch.stack((total,norm.detach())))
        if (step+1)%100==0:print('step',step+1,'loss',float(torch.stack(curve[-100:])[:,0].mean()),'seconds',round(now()-st,2))
    train_s=now()-st
    assert reader.counts['train']==info['tokens']
    np.savetxt(out/'learning.csv',torch.stack(curve).cpu().numpy(),delimiter=',',header='loss,gradient_norm')
    size=reader.save(out/'adapter')
    save_file(head.state_dict(),str(out/'head.safetensors'))
    meta(out/'trained.json',dict(train_s=train_s,adapter_bytes=size,head_bytes=(out/'head.safetensors').stat().st_size,
         **reader.counts))
    reader.net.eval();head.eval()
    evals={}
    for split in wd.SPLITS:
        before=now()
        seq,L,counts=encode(reader,split)
        probs=torch.full((len(L),3),float('nan'),dtype=torch.float32,device='cuda')
        with torch.inference_mode():
            for ix in micro(range(len(L)),L,2*a.tokens):
                probs[ix]=predictions(reader,head,seq,ix,'eval').softmax(1)
        probs=probs.cpu().numpy()
        assert np.isfinite(probs).all() and np.allclose(probs.sum(-1),1.,atol=1e-6)
        np.savez_compressed(out/f'{split}.npz',p=probs)
        evals[split]=dict(**counts,seconds=now()-before)
        print(split,evals[split])
    meta(out/'complete.json',dict(elapsed_s=now()-start,train_s=train_s,evals=evals,
                   peak=torch.cuda.max_memory_allocated(),counts=reader.counts))


if __name__=='__main__':main()

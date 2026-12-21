"""Frozen choice reader. Reads only ordered displayed strings with no question keys."""
from cl_notes_reader import *
from lmcore import Reader,now,make_run,torch,meta
import numpy as np
import argparse

@torch.inference_mode()
def observe(r,x,info):
    r.net.eval()
    formatted_inputs=[formatted(r.tok,p)for p in x]
    r.check_suffix(formatted_inputs[:4])
    enc=r.tok(formatted_inputs,add_special_tokens=False,return_attention_mask=False).input_ids
    assert fp(enc)==info['fp']
    assert [[v]for v in r.ids]==info['labels']
    lengths=list(map(len,enc))
    assert lengths==info['lengths']
    check=r.encode(formatted_inputs[:2])
    gap=r.verify(check)
    # Sorting uses only input length. Pad causally to the longest text in the batch.
    order=sorted(range(len(x)),key=lambda j:lengths[j])
    vals=[];width=16
    for j in range(0,len(x),width):
        ix=order[j:j+width]
        a=max(lengths[i]for i in ix)
        ids=np.full((len(ix),8*((a+7)//8)),r.tok.pad_token_id,dtype=np.int64)
        idx=[]
        for z,i in enumerate(ix):
            ids[z,:lengths[i]]=enc[i]
            idx.append(lengths[i]-1)
        q=(torch.tensor(ids,device='cuda'),torch.tensor(idx,device='cuda'),sum(idx)+len(ix))
        vals.append(r.logits(q))
        if j%2048==0:print('scored',j,r.counts,flush=True)
    score=torch.cat(vals).cpu().numpy()[np.argsort(order)]
    assert score.shape==(len(x),4) and np.isfinite(score).all()
    second=r.logits(check).cpu().numpy()
    direct=float(np.max(np.abs(second-score[:2])))
    print('repeat gap',direct,flush=True)
    assert direct<.8
    return score,gap,direct
def run(a):
    t0=now();m,s=a.model,a.seed
    t=qpath(m,s,'tokens');info=loads(t)
    assert info['input']==sha(qpath(m,s,'input'))
    paths=[__file__,qpath(m,s,'proof'),ROOT/'notes/215_reader_pre.md',
            *[ROOT/'src'/(n+'.py')for n in ('cl_notes','cl_notes_reader','cl_notes_qcheck','cl_delta','routes')]]
    f=make_run(rname(m,s),a,paths)
    r=Reader('olmo7',215,f,labels=LABELS,target='vo',rank=8)
    r.reset()
    # A fresh LoRA with zero second factor is already identical. Disable it explicitly.
    assert all(torch.count_nonzero(p)==0 for n,p in r.net.named_parameters()if 'lora_B'in n)
    with r.net.disable_adapter():
        score,gap,repeat=observe(r,read(m,s),info)
    assert r.counts.get('steps',0)==0 and r.counts.get('train',0)==0
    np.save(f/'logits.npy',score)
    info=dict(model=m,seed=s,reader='olmo7',reader_seed=215,disabled=True,
             tokens=sha(t),proof=sha(qpath(m,s,'proof')),input=info['input'],score=sha(f/'logits.npy'),
             counts=r.counts,err=gap,repeat=repeat,n=len(score),
             peak_mib=torch.cuda.max_memory_allocated()/2**20,seconds=now()-t0)
    meta(f/'complete.json',info)
    print('verified reader',m,s,info,flush=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('model',choices=('reference','olmo1','olmo7'))
    cli.add_argument('seed',type=int,choices=(0,*SEEDS))
    run(cli.parse_args())

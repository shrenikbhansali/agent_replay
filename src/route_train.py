"""Train from one logged action or the marked extra labels. Test outcomes read only in analysis."""
from pathlib import Path
import argparse
import hashlib
import json
import random
import numpy as np
import torch
from torch.nn import functional as F

import routes as r
from lmcore import ROOT,meta,make_run,now,Reader,sha


def training_examples(arm,log,indices,gold):
    xs=[log[i] for i in indices]
    y=[x['logged'] for x in xs]
    if arm in r.STRUCTURED:
        texts=[r.intent_prompt(x) for x in xs]
        if arm=='fine':target=gold['z'][indices]
        else:target=[[int(v==a) for v in r.governing(x,x['D'])] for x,a in zip(xs,y)]
    elif arm in ('static','observed'):
        texts=[r.prompt(x,x['D'],static=(arm=='static')) for x in xs]
        target=y
    else:
        texts=[r.prompt(x,b) for x in xs for b in [0,1]]
        if arm=='ipw':target=[[x['D'],x['logged']] for x in xs]
        else:target=gold['pair'][indices]
    return texts,torch.as_tensor(target,device='cuda',dtype=torch.long)


def objective(arm,z,t):
    if arm in ('static','observed','fine'):return F.cross_entropy(z,t)
    if arm=='partial':
        # Probability mass of all latent intents consistent with the observed route.
        return (z.logsumexp(-1)-z.masked_fill(~t.bool(),float('-inf')).logsumexp(-1)).mean()
    if arm=='uniform':return F.cross_entropy(z,t.float()/t.sum(-1,keepdim=True))
    zz=z.reshape(-1,2,r.Q)
    if arm=='mixed':return F.cross_entropy(z,t.flatten())
    diff=zz.softmax(-1)[:,1]-zz.softmax(-1)[:,0]
    if arm=='ipw':
        assignment,y=t.unbind(-1)
        sign=2*assignment[:,None]-1
        # Centering on the uniform vector is a zero-mean control variate.
        # Estimate the parameter-dependent part, not the missing constant.
        dy=2*sign*((y[:,None]==torch.arange(r.Q,device=z.device)).float()-1/r.Q)
        ce=F.cross_entropy(zz[torch.arange(len(y),device=z.device),assignment],y)
        return ce+.25*(diff.square()-2*diff*dy).sum(1).mean()
    if arm=='paired':
        vec=(t[:,:,None]==torch.arange(r.Q,device=z.device)).float()
        dy=vec[:,1]-vec[:,0]
        return F.cross_entropy(z,t.flatten())+.25*(diff-dy).square().sum(1).mean()
    raise ValueError(arm)


def infer(reader,arm,examples,style='normal',bs=64):
    factor=arm in r.STRUCTURED
    if factor:texts=[r.intent_prompt(x,style) for x in examples]
    else:texts=[r.prompt(x,b,static=(style=='resolved'),style=style) for x in examples for b in (0,1)]
    reader.check_suffix(texts[:3])
    ps=reader.predict(reader.encode(texts[i:i+bs]) for i in range(0,len(texts),bs))
    if factor:
        applied=np.array([[r.governing(x,b) for b in [0,1]] for x in examples])
        p=np.einsum('ni,nbia->nba',ps,np.eye(r.Q,dtype=ps.dtype)[applied])
        return p,ps
    return ps.reshape(-1,2,r.Q),None


def main():
    p=argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('dataset',choices=list(r.COLS))
    p.add_argument('seed',type=int)
    p.add_argument('arm',choices=r.ARMS)
    p.add_argument('--bs',type=int,default=16)
    p.add_argument('--eval-bs',type=int,default=64)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--target',default='all')
    a=p.parse_args()
    tic=now()
    arm=a.arm
    out=make_run(f'route_{a.dataset}_{a.model}_{a.seed}_{arm}',a,[__file__,r.__file__,ROOT/'src/route_prepare.py'])
    tr,log=r.read_file(a.dataset,'train',a.seed)
    ev,examples=r.read_file(a.dataset,'test',0)
    assert set(x['uid'] for x in log).isdisjoint(set(x['uid'] for x in examples))
    gold=None
    if arm not in r.SINGLE:
        key='z' if arm=='fine' else 'pair'
        gold={key:r.read_gold(tr)[key]}
    permissions=dict(n_records=len(log),num_answers_per_case=2 if arm in ('mixed','paired') else 1,
        extra='intent' if arm=='fine' else ('other side' if arm in ('mixed','paired') else None),
        train_data=sha(tr/'log.jsonl.gz'),test_data=sha(ev/'log.jsonl.gz'),
        labels_hash=hashlib.sha256(bytes(x['logged'] for x in log)).hexdigest())
    meta(out/'data.json',permissions)
    nchoices=r.COLS[a.dataset] if arm in r.STRUCTURED else r.Q
    labels=[' '+c for c in r.LETTERS[:nchoices]]
    reader=Reader(a.model,a.seed,out,labels=labels,target=a.target,lr=a.lr)
    reader.reset()
    start_batch,_=training_examples(arm,log,[0,1,2],gold)
    reader.check_suffix(start_batch)
    reader.verify(reader.encode(start_batch))
    print(permissions)
    time0=now()
    order=list(range(len(log)))
    control=hashlib.sha256()
    curves=[]
    digest=hashlib.sha256()
    for ep in range(a.epochs):
        random.Random(a.seed*1019+ep).shuffle(order)
        control.update(np.asarray(order,dtype='<i4').tobytes())
        for i in range(0,len(order),a.bs):
            texts,target=training_examples(arm,log,order[i:i+a.bs],gold)
            digest.update(('\n'.join(texts)+'\n').encode())
            x=reader.encode(texts)
            curves.append(reader.step(x,target,lambda z,t:objective(arm,z,t)))
            if len(curves)%100==0:
                loss=torch.stack(curves[-100:]).mean(0).cpu().tolist()
                print('step',len(curves),'loss,norm',[round(q,4) for q in loss],'elapsed',round(now()-time0,1),'s')
    train_s=now()-time0
    np.savetxt(out/'learning.csv',torch.stack(curves).cpu().numpy(),delimiter=',',header='loss,gradient_norm')
    num=reader.save(out/'adapter')
    meta(out/'trained.json',dict(train_s=train_s,counts=dict(reader.counts),adapter_bytes=num,
         order_hash=control.hexdigest(),input_hash=digest.hexdigest()))
    styles=['normal','reverse']
    if arm in ('static','observed'):styles+=['resolved']
    costs={}
    buf={}
    for style in styles:
        t0=now()
        prev=dict(reader.counts)
        prob,z=infer(reader,arm,examples,style,a.eval_bs)
        duration=now()-t0
        costs[style]=dict(seconds=duration,tokens=reader.counts['eval']-prev['eval'],
                          padded_tokens=reader.counts['eval_padded']-prev['eval_padded'])
        print('eval',style,costs[style])
        buf[style]=prob
        if z is not None:buf[style+'_z']=z
    np.savez_compressed(out/'pred.npz',**buf)
    meta(out/'complete.json',dict(arm=arm,elapsed_s=now()-tic,train_s=train_s,metrics_time=costs,
         peak=torch.cuda.max_memory_allocated(),setup_s=reader.setup,**reader.counts))


if __name__=='__main__':main()

"""Causal test of substitutions on static logs. Evaluation never supplies training labels."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

import version_data as data
from version_data import batch, prompt, flat, evaluation, ARMS
from lab.score import score
from binding_probe import analyze
from lmcore import ROOT, Reader, now, meta, make_run


def train():
    parser=argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('seed',type=int)
    parser.add_argument('--target',default='all')
    parser.add_argument('--bs',type=int,default=32)
    parser.add_argument('--depths',nargs='+',type=int,default=[0,64,128,256])
    parser.add_argument('--lr',type=float,default=1e-4)
    parser.add_argument('--arms',nargs='+',default=list(ARMS),choices=ARMS)
    parser.add_argument('--eval-bs',type=int,default=64)
    args=parser.parse_args()
    tic=time.monotonic()
    out=make_run(f'history_{args.model}_{args.seed}_{args.target}',args,
                 [__file__,data.__file__,ROOT/'src/binding_probe.py',
                  ROOT.parent/'autoresearch/lab/worlds.py',ROOT.parent/'autoresearch/lab/score.py',
                  ROOT.parent/'autoresearch/optional/model.py'])
    reader=Reader(args.model,args.seed,out,target=args.target,lr=args.lr)
    reader.reset()
    ev=evaluation(args.seed)
    saved={}
    prep=now()
    for name,(worlds,renderer) in ev.items():
        obs=worlds if name=='grid' else flat(flat(worlds))
        texts=[renderer(o) for o in obs]
        reader.check_suffix(texts[:2])
        saved[name]=[reader.encode(texts[i:i+args.eval_bs]) for i in range(0,len(obs),args.eval_bs)]
        with gzip.open(out/f'{name}_eval.json.gz','wt') as f:json.dump([vars(o) for o in obs],f)
    reader.verify(reader.encode([prompt(o) for o in flat(flat(ev['varied'][0]))[:4]]))
    print('evaluation prep',now()-prep)
    base=None
    for arm in args.arms:
        step0=now()
        dest=out/arm
        dest.mkdir()
        reader.reset()
        learning=[]
        evals=[]
        train_s=eval_s=0.
        yhash=hashlib.sha256()
        xhash=hashlib.sha256()
        for t in range(max(args.depths)+1):
            if t in args.depths:
                eval0=now()
                row=dict(arm=arm,depth=t)
                pred={}
                for name,(worlds,_) in ev.items():
                    if t not in (0,max(args.depths)) and name not in ('varied','grid'):continue
                    p=reader.predict(saved[name])[:,1]
                    pred[name]=p
                    if name=='grid':row[name]=analyze(worlds,p)
                    else:row[name]=score(worlds,p)[0]
                if t==0:
                    if base is None:base=pred['varied']
                    assert np.allclose(base,pred['varied'],atol=1e-5)
                np.savez_compressed(dest/f'probabilities_{t}.npz',**pred)
                eval_s+=now()-eval0
                row.update(counts=dict(reader.counts),eval_s=eval_s,train_s=train_s)
                evals.append(row)
                with (dest/'curves.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False,default=float)+'\n')
                print(arm,t,'stable,flip,inv,joint,grid_all,para_flip',
                      [round(row['varied'][k],3) for k in ('stable','flip_both','invariant_both','joint')],
                      round(np.mean([r['pass_all'] for r in row['grid']]),3),
                      round(row.get('para',{}).get('flip_both',-1),3))
            if t==max(args.depths):break
            if t==0 or t in args.depths:begin=time.monotonic()
            obs,y=zip(*batch(args.seed,t,arm,args.bs))
            texts=[prompt(o) for o in obs]
            xhash.update(('\n'.join(texts)+'\n').encode())
            yhash.update(bytes(y))
            z=reader.encode(texts)
            learning.append(reader.step(z,torch.tensor(y,device='cuda')))
            if t+1 in args.depths:train_s+=now()-begin
        costs=dict(adapter_bytes=reader.save(dest/'adapter'),peak_bytes=torch.cuda.max_memory_allocated(),
                   train_s=train_s,eval_s=eval_s,label_hash=yhash.hexdigest(),prompt_hash=xhash.hexdigest(),
                   elapsed_s=now()-step0,**reader.counts)
        np.savetxt(dest/'learning.csv',torch.stack(learning).cpu().numpy(),delimiter=',',header='loss,gradient_norm')
        meta(dest/'complete.json',costs)
    meta(out/'complete.json',dict(elapsed_s=now()-tic,setup_s=reader.setup,arms=args.arms))


if __name__=='__main__':train()

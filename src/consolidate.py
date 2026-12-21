"""Branch after learning the flexible version, with matched practice margins and targets."""
from random import Random
from dataclasses import replace
from pathlib import Path
import argparse
import hashlib
import gzip
import json
import sys
import numpy as np

import version_data as d
from lab.score import score
from lab.worlds import TRAIN, Observation, flat, outcome, prompt

ARMS=['fixed','varied','fixed_sub','varied_sub']


def stream(seed,step,arm):
    r=Random(998244353*seed+step*97+1987)
    rows=[]
    for kind,valid,num in d.GROUPS:
        for _ in range(num):
            var,q,u=r.choices(d.VALUES,k=3)
            p=var if arm.startswith('varied') else 21
            margin=r.randint(-5,5)
            case=Observation(r.choice(TRAIN),p,p,p+margin,kind,valid,r.randint(1,35),p)
            pattern=r.choice(d.PATTERNS)
            a,b,c=d.versions(p,q,u,pattern if arm.endswith('sub') else 'same','old' if kind=='audit' else 'live')
            rows.append((replace(case,original=a,interim=b,latest=c),outcome(case)))
    return rows


def validate(seed,steps=256):
    for i in range(steps):
        ref=None
        for arm in ARMS:
            rows=stream(seed,i,arm)
            key=[]
            for o,y in rows:
                assert outcome(o)==y
                key.append((o.domain,o.kind,o.verified,o.unrelated,o.age-(o.original if o.kind=='audit' else o.latest),y))
            if ref is not None: assert key==ref
            ref=key


def main():
    import torch
    from lmcore import ROOT,Reader,make_run,meta,now
    p=argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('seed',type=int)
    p.add_argument('--warm',type=int,default=384)
    p.add_argument('--depths',type=int,nargs='+',default=[0,16,64,128,256])
    p.add_argument('--target',default='all')
    p.add_argument('--lr',type=float,default=1e-4)
    a=p.parse_args()
    tic=now()
    out=make_run(f'practice_{a.model}_{a.seed}_{a.target}',a,
                 [__file__,d.__file__,ROOT.parent/'autoresearch/lab/worlds.py',ROOT.parent/'autoresearch/lab/score.py'])
    reader=Reader(a.model,a.seed,out,target=a.target,lr=a.lr)
    reader.reset()
    ev={k:v for k,v in d.evaluation(a.seed).items() if k in ('varied','fixed')}
    batches={}
    for name,(w,renderer) in ev.items():
        obs=flat(flat(w))
        texts=[renderer(o) for o in obs]
        reader.check_suffix(texts[:2])
        batches[name]=[reader.encode(texts[i:i+64]) for i in range(0,len(obs),64)]
        with gzip.open(out/f'{name}_eval.json.gz','wt') as f:json.dump([vars(o) for o in obs],f)
    validate(a.seed,max(a.depths))
    def train(rows):
        os,ys=zip(*rows)
        return reader.step(reader.encode([prompt(o) for o in os]),torch.tensor(ys,device='cuda'))
    def evaluate(dest,t):
        row=dict(arm=dest.name,depth=t)
        pred={}
        for name,(w,_) in ev.items():
            prob=reader.predict(batches[name])[:,1]
            pred[name]=prob
            row[name]=score(w,prob)[0]
        np.savez_compressed(dest/f'probabilities_{t}.npz',**pred)
        with (dest/'curves.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(dest.name,t,*[k+' (S,F,R,J) '+str([round(row[k][v],3) for v in ('stable','flip_both','invariant_both','joint')]) for k in ev])
        return pred
    st=now()
    warm=out/'warm'
    warm.mkdir()
    learn=[train(d.batch(a.seed+307,i,'forward')) for i in range(a.warm)]
    np.savetxt(warm/'learning.csv',torch.stack(learn).cpu().numpy(),delimiter=',',header='loss,gradient_norm')
    meta(warm/'complete.json',dict(seconds=now()-st,adapter_bytes=reader.save(warm/'adapter'),**reader.counts))
    reader.initial=[p.detach().clone() for p in reader.params]
    initial=evaluate(warm,a.warm)
    hashes=set()
    for arm in ARMS:
        dest=out/arm;dest.mkdir()
        reader.reset()
        h=hashlib.sha256()
        learn=[]
        train_s=eval_s=0.
        for t in range(max(a.depths)+1):
            if t in a.depths:
                st=now()
                pred=evaluate(dest,t)
                if t==0:
                    for name,x in pred.items():assert np.allclose(x,initial[name],atol=1e-6)
                start=now()
                eval_s+=start-st
            if t<max(a.depths):
                rows=stream(a.seed,t,arm)
                h.update(bytes([y for _,y in rows]))
                learn.append(train(rows))
                if t+1 in a.depths:train_s+=now()-start
        hashes.add(h.hexdigest())
        meta(dest/'complete.json',dict(train_s=train_s,eval_s=eval_s,label_hash=h.hexdigest(),
             adapter_bytes=reader.save(dest/'adapter'),peak=torch.cuda.max_memory_allocated(),**reader.counts))
        np.savetxt(dest/'learning.csv',torch.stack(learn).cpu().numpy(),delimiter=',',header='loss,gradient_norm')
    assert len(hashes)==1
    meta(out/'complete.json',dict(arms=ARMS,elapsed_s=now()-tic))


if __name__=='__main__':main()

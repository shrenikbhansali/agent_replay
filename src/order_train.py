"""Cross presentation and edit exposure using one fixed set of recorded actions."""
import argparse
import hashlib
import json
import random
import numpy as np
import torch

from lmcore import ROOT,Reader,make_run,meta,now
import route_train as tr
import routes as r

MODES=['confounded','crossed','paired']
VIEWS=['normal','reverse','synonym','extra','rows']


def rendering(log,mode,seed):
    # One reversal on each D=0 case vs a permutation of that exact indicator vector.
    rev=[int(x['D']==0) for x in log]
    if mode!='confounded':random.Random(seed+445003).shuffle(rev)
    return rev


def view(x,b,k):
    rev=k in ('synonym','extra','reverse')
    text=r.prompt(x,b,style='reverse' if rev else 'normal')
    if k in ('normal','reverse'):return text
    if k=='synonym':return text.replace('Intent | Current | Original','Intent | Active today | At intake')
    lines=text.split('\n')
    L=len(x['catalog'])
    # Two lines of fixed prefix, L lines of routing table, then customer text.
    assert lines[1].startswith('Intent |') and lines[1+L].count(' | ')==2
    if k=='rows':lines[2:2+L]=lines[2:2+L][::-1]
    elif k=='extra':
        lines[1]='Intent | Current | Superseded interim | Original'
        rng=random.Random('interim-'+x['uid'])
        for j in range(2,2+L):
            t,p,q=lines[j].split(' | ')
            lines[j]=' | '.join([t,p,rng.choice(r.LETTERS[:3]),q])
    else:raise ValueError(k)
    return '\n'.join(lines)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('dataset')
    p.add_argument('seed',type=int)
    p.add_argument('mode',choices=MODES)
    p.add_argument('--bs',type=int,default=16)
    p.add_argument('--eval-bs',type=int,default=64)
    args=p.parse_args()
    tic=now()
    out=make_run(f'order_{args.dataset}_{args.model}_{args.seed}_{args.mode}',args,[__file__,r.__file__,tr.__file__])
    train_src,log=r.read_file(args.dataset,'train',args.seed)
    test_src,ev=r.read_file(args.dataset,'test',0)
    mode=args.mode
    both=mode=='paired'
    y=r.read_gold(train_src)['pair'] if both else [x['logged'] for x in log]
    reader=Reader(args.model,args.seed,out,labels=[' A',' B',' C'])
    reader.reset()
    order=list(range(len(log)))
    random.Random(args.seed*1019).shuffle(order)
    rev=rendering(log,mode,args.seed)
    counts=np.zeros((2,2),int)
    for x,k in zip(log,rev):counts[x['D'],k]+=1
    data=dict(n=len(order),nlabels=len(order)*(2 if both else 1),D_by_reversal=counts.tolist(),
        order_hash=hashlib.sha256(np.asarray(order,dtype='<i4').tobytes()).hexdigest(),
        logged_hash=hashlib.sha256(bytes(x['logged'] for x in log)).hexdigest())
    meta(out/'data.json',data)
    print('observation x reversed',counts.tolist())
    start=now()
    learning=[]
    for j in range(0,len(order),args.bs):
        ids=order[j:j+args.bs]
        texts=[r.prompt(log[i],b,style='reverse' if rev[i] else 'normal')
                  for i in ids for b in ([0,1] if both else [log[i]['D']])]
        if j==0:reader.check_suffix(texts[:3])
        t=torch.as_tensor(y[ids] if both else [y[i] for i in ids],device='cuda',dtype=torch.long)
        arm='paired' if both else 'observed'
        learning.append(reader.step(reader.encode(texts),t,lambda z,t:tr.objective(arm,z,t)))
        if len(learning)%200==0:
            print(len(learning),'step loss',float(torch.stack(learning[-200:])[:,0].mean()),now()-start)
    train_s=now()-start
    size=reader.save(out/'adapter')
    np.savetxt(out/'learning.csv',torch.stack(learning).cpu().numpy(),delimiter=',',header='loss,gradient_norm')
    metrics={};buf={}
    for name in VIEWS:
        begin=now()
        before=reader.counts['eval']
        texts=[view(x,b,name) for x in ev for b in (0,1)]
        reader.check_suffix(texts[:2])
        ps=reader.predict(reader.encode(texts[i:i+args.eval_bs]) for i in range(0,len(texts),args.eval_bs))
        buf[name]=ps.reshape(-1,2,3)
        metrics[name]=dict(seconds=now()-begin,tokens=reader.counts['eval']-before)
        print(name,metrics[name])
    np.savez_compressed(out/'pred.npz',**buf)
    meta(out/'complete.json',dict(train_s=train_s,elapsed=now()-tic,eval_cost=metrics,counts=reader.counts,
         peak=torch.cuda.max_memory_allocated(),adapter_bytes=size))


if __name__=='__main__':main()

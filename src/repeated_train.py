import argparse,random,hashlib
from pathlib import Path
import numpy as np
import torch
from lmcore import ROOT,Reader,make_run,meta,now,sha
import reload
import routes as r
import route_train as tr
import repeated_data as d


def warm_source(dataset,model,seed):
    names=[x.parent for x in (ROOT/'runs').glob(f'route_{dataset}_{model}_{seed}_observed_*/pred.npz')
            if (x.parent/'complete.json').exists() or (x.parent/'recovered.json').exists()]
    assert len(names)==1,names
    return names[0]


def probe(reader,examples,pol,out,step,bs):
    buf={};counts={}
    # Old world is literally the same prompt under rename, split and sparse interventions.
    def process(key,texts):
        st=now()
        tokens=reader.counts['eval']
        val=reader.predict(reader.encode(texts[i:i+bs]) for i in range(0,len(texts),bs))
        buf[key]=val
        counts[key]=dict(n=len(texts),tokens=reader.counts['eval']-tokens,seconds=now()-st)
    process('blank',[d.blank(x) for x in examples])
    process('deployed',[r.prompt(d.view(x,pol,'rename'),0) for x in examples])
    for k in ('rename','split','sparse'):
        process(k,[r.prompt(d.view(x,pol,k),1) for x in examples])
    process('original',[r.prompt(x,j) for x in examples for j in (0,1)])
    print('tested',step,round(sum(z['seconds'] for z in counts.values()),3))
    buf['original']=buf['original'].reshape(-1,2,3)
    np.savez_compressed(out/f'pred_{step}.npz',**buf)
    meta(out/f'eval_{step}.json',counts)
    return counts


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('dataset')
    ap.add_argument('seed',type=int)
    ap.add_argument('arm',choices=d.ARMS)
    ap.add_argument('--eval-bs',type=int,default=64)
    ap.add_argument('--lr',type=float,default=1e-4)
    a=ap.parse_args()
    start=now()
    out=make_run(f'repeated_{a.dataset}_{a.model}_{a.seed}_{a.arm}',a,
                 [__file__,d.__file__,r.__file__,tr.__file__,reload.__file__])
    source=warm_source(a.dataset,a.model,a.seed)
    log=d.training(a.dataset,a.seed,a.arm)
    test,ev=r.read_file(a.dataset,'test',0)
    policy=d.policies(a.dataset,a.seed)
    info=dict(examples=len(log),parent=source.name,parent_sha=sha(source/'adapter'/'adapter_model.safetensors'),
         practice_input=sha(d.DEST/a.dataset/str(a.seed)/'stable.jsonl.gz'),stable_labels=hashlib.sha256(bytes(x['stable'] for x in log)).hexdigest(),
         previous_label_count=len(log) if a.arm=='replay' else 0,
         new_label_count=len(log)*(2 if a.arm=='fresh' else 1),
         example_hash=hashlib.sha256(' '.join(t['input']['uid'] for t in log).encode()).hexdigest())
    meta(out/'data.json',info)
    reader=Reader(a.model,a.seed,out,labels=[' A',' B',' C'],lr=a.lr)
    reload.restore(reader,source,as_initial=True)
    reader.reset()
    ctrl=tr.infer(reader,'observed',ev[:32],bs=64)[0]
    with np.load(source/'pred.npz') as archive:
        diff=float(np.max(abs(ctrl-archive['normal'][:32])))
    print('reload',diff,source.name)
    assert diff<1e-5
    evals={}
    if a.arm=='same':evals[0]=probe(reader,ev,policy,out,0,a.eval_bs)
    losses=[];train_s=0.;digest=hashlib.sha256()
    fit=now()
    for i in range(0,len(log),16):
        examples=[z for x in log[i:i+16] for z in d.example(x,a.arm)]
        texts,y=zip(*examples)
        if i==0:reader.check_suffix(texts[:4])
        digest.update(bytes(y))
        labels=torch.tensor(y,device='cuda',dtype=torch.long)
        losses.append(reader.step(reader.encode(list(texts)),labels))
        if len(losses)%128==0:
            print('step',len(losses),'loss',float(torch.stack(losses[-128:])[:,0].mean()),'s',round(now()-fit,2))
        if len(losses) in d.CHECKPOINTS:
            train_s+=now()-fit
            evals[len(losses)]=probe(reader,ev,policy,out,len(losses),a.eval_bs)
            fit=now()
    assert len(losses)==512
    size=reader.save(out/'adapter')
    np.savetxt(out/'curve.csv',torch.stack(losses).cpu().numpy(),delimiter=',',header='loss,gradient_norm')
    meta(out/'complete.json',dict(adapter_bytes=size,train_s=train_s,elapsed=now()-start,evals=evals,
        supervised_label_hash=digest.hexdigest(),counts=reader.counts,reload=diff,
        peak_bytes=torch.cuda.max_memory_allocated()))


if __name__=='__main__':main()

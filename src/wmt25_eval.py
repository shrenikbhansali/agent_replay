"""Locked WMT22 proxy applied to later ESA material. Verify on a previous evaluation batch first."""
from lmcore import ROOT,Reader,now,make_run,meta,sha
import numpy as np
import argparse
import json
import torch
from safetensors.torch import load_file
import wmt_data as wd
import wmt_train as wt
from reload import restore


def run(a):
    t0=now()
    prior,=[p.parent for p in (ROOT/'runs').glob(f'wmt_{a.model}_{a.seed}_*/complete.json')]
    args=json.loads((prior/'args.json').read_text())
    assert args['model']==a.model and args['seed']==a.seed
    out=make_run(f'esa_{a.model}_{a.seed}',a,[__file__,wd.__file__,wt.__file__,ROOT/'src/reload.py',ROOT/'src/rubric_train.py'])
    r=Reader(a.model,a.seed,out)
    r.reset()
    restore(r,prior)
    head=torch.nn.Linear(r.net.config.hidden_size,3,device='cuda',dtype=torch.float32)
    head.load_state_dict(load_file(str(prior/'head.safetensors'),device='cuda'),strict=True)
    head.eval()
    t1=now()
    print('restored',prior.name,r.setup)
    with torch.inference_mode():
        seq,L,_=wt.encode(r,'23ende')
        ref=np.load(prior/'23ende.npz')['p']
        batches=list(wt.micro(range(len(L)),L,2*args['tokens']))
        check=0.;tested=0
        for ix in (batches[0],batches[len(batches)//2],batches[-1]):
            prob=wt.predictions(r,head,seq,ix,'eval').softmax(1).cpu().numpy()
            check=max(check,float(abs(prob-ref[ix]).max()))
            tested+=len(ix)
        print('reference test',tested,'maximum error',check)
        assert check<1e-5
        seq,L,info=wt.encode(r,'25esa')
        print('dataset',info)
        assert info['n']==8520
        t2=now()
        p=np.full((len(L),3),np.nan)
        plan=list(wt.micro(range(len(L)),L,24576))
        for j,ix in enumerate(plan):
            prob=wt.predictions(r,head,seq,ix,'eval').softmax(1).cpu().numpy()
            p[ix]=prob
            if j%50==0 or j+1==len(plan):print(j+1,len(plan),round(now()-t2,2))
    assert np.all(np.isfinite(p)) and np.allclose(p.sum(1),1.)
    fn=out/'25esa.npz'
    np.savez_compressed(fn,p=p)
    info.update(training=prior.name,prior_hash={key:sha(prior/key) for key in ['head.safetensors','adapter/adapter_model.safetensors','complete.json']},
        test_n=tested,test_max=check,load_s=t1-t0,prep_s=t2-t1,infer_s=now()-t2,total_s=now()-t0,sha256=sha(fn),
        counts=r.counts,peak=torch.cuda.max_memory_allocated())
    print(info)
    meta(out/'done.json',info)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('seed',type=int)
    run(p.parse_args())

"""Single-pass LoRA histories for the masked Europarl audit in note 115."""
import argparse
import torch
from euro import *
from lmcore import Reader,make_run,now

FILES=('sent.py','euro.py','euro_source.py','euro_fit.py','lmcore.py')


def learn(args):
    design()
    sid=args.sid
    assert 0<=sid<len(STREAMS)
    model,seed=STREAMS[sid]
    assert digest(PREP)==args.signature
    spec=load(PREP)
    assert spec['code']==codes(spec['code'])
    out=make_run(fitname(sid),args,[PREP,PLAN,*[ROOT/'src'/f for f in FILES]])
    # Only training inputs.
    d=data(sid,'train')
    assert d['x'].shape==(TRAIN,WIDTH)
    net=Reader(model,seed,out,labels=options(model),target='all',rank=8,lr=1.e-4)
    net.reset()
    assert gpu(sid) in net.device.lower() and net.ids==d['letters'].tolist()
    def batch(ids):
        lengths=d['length'][ids]
        x=d['x'][ids,:int(lengths.max())]
        return torch.as_tensor(x,device='cuda',dtype=torch.long),torch.as_tensor(lengths-1,device='cuda',dtype=torch.long),int(lengths.sum())
    order=indices(seed)
    assert len(np.unique(order))==TRAIN
    batches=order.reshape(-1,16)
    ver=net.verify(batch(batches[0,:2]))
    spec=dict(**ident(sid),signature=args.signature,hashes=digest(out/'hashes.json'),readout=ver,device=net.device,setup=net.setup)
    result={};log=[]
    t=now()
    for step,ids in enumerate(batches,1):
        y=d['key'][ids]
        assert 0<=y.min()<=y.max()<=1
        log.append(net.step(batch(ids),torch.as_tensor(y,dtype=torch.long,device='cuda')))
        if step in STEPS:
            label=SNAPS[STEPS.index(step)]
            p=out/label
            p.mkdir()
            net.save(p/'adapter')
            result[label]=digest(p/'adapter/adapter_model.safetensors')
            print('save',step,label,result[label])
        if step%32==0:
            print('step',step,'loss/norm',torch.stack(log[-32:]).mean(0).cpu().tolist(),'time',round(now()-t,1))
    elapsed=now()-t
    assert len(result)==len(set(result.values()))==3 and net.counts['steps']==512
    tab=torch.stack(log).cpu().numpy()
    assert np.isfinite(tab).all()
    summary=save(out/'steps.npz',batches=batches,values=tab)
    print('complete',stamp(out/'complete.json',dict(**spec,adapters=result,summary=summary,seconds=elapsed,
                       counts=net.counts,peak=int(torch.cuda.max_memory_allocated()))))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('sid',type=int,choices=range(6))
    ap.add_argument('signature')
    learn(ap.parse_args())


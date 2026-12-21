"""Inference for one candidate over repeated search results, and a consistency loss."""
import torch
import numpy as np
from cl_ground import roll
def joint(logit,lab):
    assert logit.ndim==lab.ndim==2 and logit.shape==lab.shape
    z=logit.log_softmax(-1).gather(1,lab)
    return -z.reshape(-1,4,4).sum(1).logsumexp(1).mean()/4
def decide(z,idx,lab,kind,seed):
    assert kind in ('fixed','votes','guess')
    assert np.isfinite(z).all()and z.shape==lab.shape==(768,4)
    assert np.array_equal(np.bincount(idx),np.full(96,8))
    if kind=='guess':
        win=np.array([roll('206 blind',seed,i).randrange(4)for i in range(96)])
    else:
        data=z.astype(np.float64)if kind=='fixed'else np.eye(4)[z.argmax(1)]
        score=np.zeros((96,4))
        np.add.at(score,idx,np.take_along_axis(data,lab,1))
        win=score.argmax(1)
    # Each label index is the handle, not the display position.
    y=lab[np.arange(768),win[idx]]
    assert np.array_equal(np.bincount(y),np.full(4,192))
    return y,win
def checks():
    torch.manual_seed(206);torch.set_num_threads(1)
    from itertools import product
    for j in range(12):
        a=torch.stack([torch.randperm(4)for i in range(2)])
        lab=torch.cat([torch.stack([v.roll(i)for i in range(4)])for v in a])
        z=torch.randn(8,4,dtype=torch.float64,requires_grad=True)
        p=z.softmax(-1)
        total=[]
        for off in range(0,8,4):
            good=[]
            for trial in product(range(4),repeat=4):
                sequence=[lab[off+t].tolist().index(x)for t,x in enumerate(trial)]
                if len(set(sequence))==1:
                    good.append(torch.stack([p[off+t,c]for t,c in enumerate(trial)]).prod())
            assert len(good)==4
            total.append(-torch.stack(good).sum().log())
        target=sum(total)/8
        val=joint(z,lab)
        assert abs((target-val).item())<1e-10
        grad=torch.autograd.grad(target,z)[0]
        assert (grad-torch.autograd.grad(val,z)[0]).abs().max()<1e-10
        delta=torch.repeat_interleave(torch.randn(2,4,dtype=torch.float64)*100,4,dim=0)
        def posterior(x):return x.gather(1,lab).reshape(2,4,4).sum(1).softmax(-1)
        assert (posterior(z)-posterior(z+delta)).abs().max()<1e-11
    rng=np.random.default_rng(206)
    idx=np.repeat(np.arange(96),8)
    lab=np.vstack([np.roll(v,i)for v in [rng.permutation(4)for _ in range(192)]for i in range(4)])
    y0=rng.integers(0,4,size=96)
    raw=rng.normal(size=(768,4))
    raw[np.arange(768),lab[np.arange(768),y0[idx]]]+=12.
    for k in ('fixed','votes'):
        y,win=decide(raw,idx,lab,k,301)
        assert np.array_equal(win,y0)
        assert np.array_equal(y,raw.argmax(1))
    assert np.array_equal(decide(raw,idx,lab,'guess',301)[0],decide(-raw,idx,lab,'guess',301)[0])
    print('verified 12 paired gradient and invariance cases and 96 recovered winners')
if __name__=='__main__':checks()

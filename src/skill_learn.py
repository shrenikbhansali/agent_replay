"""Study 229 and later experiments. Training reads only exposed traces, never room contents."""
import argparse
import torch
import torch.nn.functional as F
from skill_experience import *
from skill_prior import get_reader,inputs,score
from lmcore import make_run,now,meta

def staff():
    return [ROOT/'src'/f'skill_{n}.py'for n in ('nouns','prior','rooms','search','experience','learn')]

def grid(r,txt):
    return score(r,txt).reshape(3,T,L)

def verify_zero(r,txt,model):
    z=grid(r,txt)
    gap=np.max(np.abs(z-raw_prior(model)))
    # The full-grid comparison can be sensitive to different kernels on different devices.
    assert gap<.25,gap
    print('zero check',gap,'top one disagreement',float((z.mean(0).argmax(1)!=prior(model).argmax(1)).mean()))
    return z,float(gap)

def select_text(pairs,text,seed,batch,steps):
    rng=random.Random(seed)
    rows=[]
    for _ in range(batch*steps):
        g,x,y,*_=rng.choice(pairs)
        q=(rng.randrange(3)*T+g)*L
        rows.extend((text[q+x],text[q+y]))
    return rows

def learn(r,traintext,batch=16):
    """Each pair is offered in two independent windows, both scored with the same weights."""
    def compare(z,ys):
        odds=(z[:,1]-z[:,0]).reshape(-1,2)
        return F.softplus(odds[:,1]-odds[:,0]).mean()
    pack=2*batch
    assert len(traintext)%pack==0
    vals=[]
    for offset in range(0,len(traintext),pack):
        b=r.encode(traintext[offset:offset+pack])
        vals.append(r.step(b,None,extra=compare))
    v=torch.stack(vals)
    assert torch.isfinite(v).all()
    return v.cpu().tolist()

def trial(a):
    before=now()
    f=logname(a.n,a.seed,a.model)
    d=make_run(f'skills_w{a.n}_{a.model}_{a.seed}_{a.mode}',a,staff()+[f,VOC,ROOT/'notes/229_internalize_pre.md'])
    trace=read_traces(d/'code'/f.name)
    pairs=draw_pairs(trace,a.mode,a.seed)
    assert pairs
    text=inputs(vocab)
    r=get_reader(a.model,a.seed,d,lr=a.lr)
    zero,gap=verify_zero(r,text,a.model)
    np.save(d/'zero.npy',zero)
    start=now()
    traintext=select_text(pairs,text,a.seed,a.batch,a.steps)
    learning=[]
    history={}
    for end in sorted(set((min(12,a.steps),a.steps))):
        part=traintext[2*a.batch*len(learning):2*a.batch*end]
        learning.extend(learn(r,part,a.batch))
        assert r.counts['steps']==end
        out=grid(r,text)
        name=f'step{end}.npy'
        np.save(d/name,out)
        history[str(end)]=dict(counts=r.counts.copy(),sha=sha(d/name),elapsed=now()-start)
        print(end,learning[-1],history[str(end)],flush=True)
    meta(d/'learning.json',learning)
    size=r.save(d/'adapter')
    meta(d/'complete.json',dict(model=a.model,mode=a.mode,n=a.n,seed=a.seed,steps=a.steps,lr=a.lr,batch=a.batch,
        log=sha(f),n_pairs=len(pairs),n_traces=len(trace),train=ghash(json.dumps(traintext)),time=now()-before,
        peak_mib=torch.cuda.max_memory_allocated()/2**20,history=history,zero=sha(d/'zero.npy'),gap=gap,size=size,
        adapter=sha(d/'adapter/adapter_model.safetensors')))
    print('completed',d.name,len(pairs),now()-before,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=('olmo1','olmo7','olmo13'))
    p.add_argument('mode',choices=modes)
    p.add_argument('--n',type=int,default=512)
    p.add_argument('--seed',type=int,default=228)
    p.add_argument('--steps',type=int,default=40)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--lr',type=float,default=3e-5)
    trial(p.parse_args())


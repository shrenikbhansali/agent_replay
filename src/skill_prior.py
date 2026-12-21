"""Frozen reusable action priors, evaluated independently of any room or task."""
import argparse, json
import numpy as np
import torch
from lmcore import Reader,make_run,now,meta,sha,ROOT
from skill_nouns import VOC,prompt

def inputs(names):
    return [prompt(t,l,k) for k in range(3) for t in names['target'].values() for l in names['location'].values()]

def get_reader(model,seed,dst,lr=3e-5):
    r=Reader(model,seed,dst,labels=(' no',' yes'),target='full',rank=8,lr=lr)
    n=r.net.config
    assert n.num_attention_heads==n.num_key_value_heads
    expected=n.num_hidden_layers*8*(8*n.hidden_size+3*(n.hidden_size+n.intermediate_size))
    assert sum(p.numel() for p in r.params)==expected
    r.reset()
    return r

@torch.inference_mode()
def score(r,text,batch=64):
    r.net.eval()
    result=[]
    for i in range(0,len(text),batch):
        z=r.logits(r.encode(text[i:i+batch]))
        result.append(z[:,1]-z[:,0])
    d=torch.cat(result).cpu().numpy()
    assert np.isfinite(d).all()
    return d

def run(a):
    start=now()
    names=json.loads(VOC.read_text())
    dst=make_run('skills_prior_'+a.model,a,[__file__,ROOT/'src/skill_nouns.py',VOC,ROOT/'notes/226_codesign.md'])
    r=get_reader(a.model,226,dst)
    texts=inputs(names)
    r.check_suffix(texts[::47])
    gap=r.verify(r.encode(texts[:3]))
    t0=now()
    out=score(r,texts).reshape(3,len(names['target']),len(names['location']))
    times=now()-t0
    assert r.counts['train']==0
    np.save(dst/'prior.npy',out)
    meta(dst/'complete.json',dict(model=a.model,score=sha(dst/'prior.npy'),vocab=sha(VOC),prompt=sha(ROOT/'src/skill_nouns.py'),
       readout=gap,shape=out.shape,wall=now()-start,score_time=times,counts=r.counts,
       peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print('done',a.model,times,r.counts,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=('olmo1','olmo7','olmo13'))
    run(p.parse_args())


"""231. Multiple fresh adapters within one model load. Sealed source, no test access."""
import argparse, json, random
import numpy as np
import torch
from lmcore import make_run,now,meta
from skill_folds import source,SEEDS
from skill_tetrad import update
from skill_learn import select_text,learn,staff,verify_zero,grid
from skill_prior import score,inputs,get_reader
from skill_cross import cross_modes,train_inputs,squares
from skill_experience import modes,draw_pairs,read_traces
from skill_search import ROOT,VOC,vocab,T,L,ghash,sha,new_target
ARMS=(*modes,*cross_modes,'binary')

def binary_input(log,txt,seed,N=1280):
    hits=[]; misses=[]
    for e in log:
        for o in e.trace:
            hits.extend(g*L+o.loc for g in sorted(o.visible))
            misses.extend(g*L+o.loc for g in range(T)if g not in o.visible)
    rng=random.Random(seed)
    y=[i%2 for i in range(N)]
    x=[txt[rng.choice(hits if v else misses)+T*L*rng.randrange(3)]for v in y]
    return x,y,len(hits)+len(misses)

def coursework(log,txt,seed,mode,steps=40):
    if mode in modes:
        pairs=draw_pairs(log,mode,seed)
        return select_text(pairs,txt,seed,16,steps),None,len(pairs)
    if mode in cross_modes:
        sq=squares(log,mode,seed)
        return train_inputs(sq,txt,seed,steps=steps),None,len(sq)
    if mode=='binary':
        return binary_input(log,txt,seed,32*steps)
    raise ValueError(mode)
def train(r,mode,windows,y):
    if mode in modes:return learn(r,windows)
    if mode in cross_modes:return update(r,windows,mode)
    assert mode=='binary'
    vals=[]
    for j in range(0,len(windows),32):
        vals.append(r.step(r.encode(windows[j:j+32]),torch.tensor(y[j:j+32],device='cuda',dtype=torch.long)))
    v=torch.stack(vals)
    assert torch.isfinite(v).all()
    return v.cpu().tolist()
def run(a):
    start=now()
    src=source(a.seed,a.model)
    dst=make_run(f'skills_fit_{a.model}_{a.seed}',a,staff()+[__file__,ROOT/'src/skill_folds.py',
       ROOT/'src/skill_cross.py',ROOT/'src/skill_tetrad.py',src,VOC,ROOT/'notes/231_crossover_pre.md'])
    log=read_traces(dst/'code'/src.name)
    assert all(not new_target(e.task.name,a.seed)for e in log)
    txt=inputs(vocab)
    r=get_reader(a.model,a.seed,dst)
    zero,gap=verify_zero(r,txt,a.model)
    np.save(dst/'base.npy',zero)
    test=txt[::181]
    zref=score(r,test)
    results={}
    for mode in ARMS:
        start_mode=now()
        r.reset()
        assert np.array_equal(score(r,test),zref)
        windows,y,count=coursework(log,txt,a.seed,mode)
        assert len(windows)==1280
        ls=train(r,mode,windows,y)
        assert r.counts['steps']==40 and len(ls)==40
        z=grid(r,txt)
        path=dst/(mode+'.npy')
        np.save(path,z)
        meta(dst/(mode+'.loss.json'),ls)
        size=r.save(dst/mode)
        results[mode]=dict(counts=r.counts.copy(),train=ghash(json.dumps([windows,y])),available=count,
            elapsed=now()-start_mode,sha=sha(path),adapter=sha(dst/mode/'adapter_model.safetensors'),
            bytes=size,peak_mib=torch.cuda.max_memory_allocated()/2**20)
        meta(dst/'progress.json',results)
        print('complete arm',a.seed,a.model,mode,count,round(results[mode]['elapsed'],3),flush=True)
    assert results['separate']['train']==results['replay']['train']
    meta(dst/'complete.json',dict(model=a.model,seed=a.seed,traces=len(log),history=results,zero=sha(dst/'base.npy'),
        diff=gap,source=sha(src),seconds=now()-start))
    print('done',a.seed,a.model,now()-start,flush=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('model',choices=('olmo1','olmo7','olmo13'))
    cli.add_argument('seed',type=int,choices=SEEDS)
    run(cli.parse_args())


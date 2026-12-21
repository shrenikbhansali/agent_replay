"""322. Two passes over each incoming batch for both views. The reader and splits stay identical."""
import os,sys
import inspect_reader as reader
from inspect_reader import ROOT,sha,read,write
import numpy as np
def epochs(a,train,j):
    assert a.steps==150*a.epochs>0 and 0<=j<4
    rng=np.random.default_rng(np.random.SeedSequence([a.seed,j,322]))
    now,ok,judge=train.fold(j)
    pool=np.intersect1d(now,ok)
    assert 599<=len(pool)<=600 and not set(pool)&set(train.judge)
    blocks=[]
    for epoch in range(a.epochs):
        z=[]
        for v in range(2):
            r=rng.permutation(pool)
            ids=np.resize(r,600)
            assert np.array_equal(np.sort(ids[:len(pool)]),pool)
            z.append(ids.reshape(75,8))
        blocks.append(np.stack(z,axis=1).reshape(-1,8))
    d=np.concatenate(blocks,axis=0)
    assert d.shape==(a.steps,8)
    assert set(d.ravel())==set(pool)
    for v in [0,1]:
        counts=np.bincount(d[v::2].ravel(),minlength=3000)
        assert counts[pool].min()==a.epochs and counts.sum()==600*a.epochs
    return d
old=reader.sources
def ingredients():return old()+[ROOT/'src'/'inspect_cycle.py',ROOT/'notes/322_cycles_pre.md']
def launch(m,p,k,s,e):
    a=reader.parse([m,p,k,'e'+e,'--seed',s])
    a.epochs=int(e);a.steps=a.epochs*150
    assert a.epochs in (1,2,3,4)
    reader.run(a)
def check(job):
    import inspect_audit as audit
    audit.schedule=epochs
    audit.sources=ingredients
    audit.confirm(job)
    d=audit.locate(job)
    meta=read(d/'reader_check.json')
    assert meta['used']==meta['n']-meta['withheld']
    write(d/'cycle_check.json',dict(check=sha(d/'reader_check.json'),code=sha(ROOT/'src'/'inspect_cycle.py')))
def issue(job):
    import inspect_audit as audit
    audit.schedule=epochs;audit.sources=ingredients
    from inspect_issue import run
    d=audit.locate(job)
    assert read(d/'cycle_check.json')==dict(check=sha(d/'reader_check.json'),code=sha(ROOT/'src'/'inspect_cycle.py'))
    run(job)
if __name__=='__main__':
    reader.schedule=epochs;reader.sources=ingredients
    if sys.argv[1]in ('check','issue','both'):
        for job in sys.argv[2:]:
            if sys.argv[1]!='issue':check(job)
            if sys.argv[1]!='check':issue(job)
    else:launch(*sys.argv[1:])

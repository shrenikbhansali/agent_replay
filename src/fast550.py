"""Reuse study 511's exact vocabulary-size cache during per-token checks in 550."""
import sqlite3,sys,os
import mark550 as bench
from seal511 import FixedSize
from mark550 import ROOT,Path,sha,put,load
report=bench.report
def run(mode,*args):
    wrappers=[]
    def check(d,tr,*rest):
        if not wrappers:wrappers.append(FixedSize(tr))
        assert wrappers[0].inner is tr
        return report(d,wrappers[0],*rest)
    bench.report=check
    job=os.environ['SLURM_JOB_ID']
    params=args if mode=='score'else args[1:]
    a=bench.config(*params)
    root=bench.path(a,job if mode=='score'else args[0])
    proof={p.name:sha(p)for p in (Path(__file__),ROOT/'notes/550_runtime.md',ROOT/'src/seal511.py',ROOT/'src/mark550.py')}
    if mode=='score':
        bench.run(*args);out=root;src=sha(root/'complete.json')
    else:
        assert mode=='verify'
        meta=load(root/'speed.json')
        assert meta['source']==sha(root/'complete.json')and meta['pins']==proof and meta['job']==args[0]
        bench.replay(*args)
        out=bench.OUT/a.m/(a.v+a.draw);src=sha(out/'verify.json')
    [w]=wrappers;w.check()
    if mode=='verify':assert w.original==meta['vocab']and w.bound==meta['size']and w.calls==meta['calls']
    print('cached',put(out/'speed.json',dict(pins=proof,source=src,job=job,vocab=w.original,size=w.bound,calls=w.calls)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

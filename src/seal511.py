"""Memoize the immutable vocabulary size, preserving every original validation and prediction."""
import sqlite3,sys,os,time,hashlib
from pathlib import Path
from trace499 import hx,put,sha,ROOT
class FixedSize:
    def __init__(self,tr):
        self.inner=tr;self.bound=len(tr)
        self.original=hx(tr.get_vocab())
        self.calls=0;self.check()
    def check(self):
        d=self.inner.get_vocab()
        assert self.bound==len(self.inner)==len(d) and hx(d)==self.original
        assert min(d.values())==0 and max(d.values())<self.bound
    def __len__(self):
        self.calls+=1
        return self.bound
    def __getattr__(self,k):
        return getattr(self.inner,k)
    def __call__(self,*a,**kw):
        return self.inner(*a,**kw)
def run(q,m,o,*jobs):
    start=time.monotonic()
    if q=='500':
        import read500 as module
        dest=module.place(m,o)
    else:
        assert q=='503'
        import seal503 as module
        dest=module.root(m,o)
    assert not(dest/'predictions.json').exists()and not(dest/'seal.json').exists()
    tr=FixedSize(module.tok(m))
    raw=module.tok
    def reuse(k):
        assert k==m
        return tr
    module.tok=reuse
    print('vocab',tr.bound,tr.original,flush=True)
    module.seal(m,o,*jobs)
    module.tok=raw
    tr.check()
    assert tr.calls>0
    report=dict(seal=sha(dest/'seal.json'),wrapper=sha(Path(__file__)),size=tr.bound,digest=tr.original,queries=tr.calls,
        model=m,order=o,suite=q,seconds=time.monotonic()-start,job=os.environ['SLURM_JOB_ID'],inputs=jobs)
    print(put(dest/'vocabulary.json',report))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

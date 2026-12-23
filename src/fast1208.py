"""Use one vocabulary-size query per panel, preserving all input checks in the original report."""
import sys,os,sqlite3
from pathlib import Path
import report1208 as r
class Vocabulary:
    def __init__(self,tokenizer):
        self.tokenizer=tokenizer
        self.n=len(tokenizer)
    def __len__(self):return self.n
    def __getattr__(self,k):return getattr(self.tokenizer,k)
def report(name,tags):
    r.test()
    direct=r.extract
    def cached(node,tk,*rest):
        proxy=Vocabulary(tk)
        out=direct(node,proxy,*rest)
        assert len(tk)==len(proxy)
        print('verified outputs',node.name,rest[2],flush=True)
        return out
    r.extract=cached
    try:panels,grid,runs=r.collect(tags)
    finally:r.extract=direct
    cells,changes,interactions=r.analyze(panels,grid)
    files=[Path(__file__),Path(r.__file__),Path(r.u.__file__),Path(r.old.__file__),
           r.PLAN,r.ROOT/'src/bxproof.py',r.ROOT/'src/intervals1168.py']
    result=dict(panels=panels,runs=runs,cells=cells,changes=changes,interactions=interactions,
                views=r.VIEWS,columns=r.COLUMNS,job=os.environ['SLURM_JOB_ID'],
                sources={str(k.relative_to(r.ROOT)):r.sha(k)for k in files})
    first=r.OUT/'first.json'
    if first.exists():
        prior=r.load(first)
        assert prior['panels']==panels
        for job in set(prior['runs'])&set(runs):assert prior['runs'][job]==runs[job]
        if set(prior['runs'])==set(runs):
            for k in ('cells','changes','interactions'):assert prior[k]==result[k]
    r.freeze(r.OUT/(name+'.json'),result)
if __name__=='__main__':
    os.umask(0o077)
    report(sys.argv[1],sys.argv[2:])

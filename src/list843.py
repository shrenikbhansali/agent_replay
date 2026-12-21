"""Four fixed-token displays. Use the same paired estimator as study 835."""
import sqlite3,sys,os
import serve842 as trainer
from serve842 import ROOT,Path,hx,sha,load,put,config,design,src,ARMS
from joint674 import view
import score835 as prior
OUT=ROOT/'results/program/843'
original=view(prior.seal,trainer=trainer,config=config)
def seal(m,policies):
    a,b,c=original(m,policies)
    for i in range(4):
        assert len({x['padded']for x in c if x['stage']==i})==1
    return a,b,c
grade=view(prior.grade,src=src,seal=seal)
def run(m,reps):
    assert reps in ('1','123');n=len(reps)
    rows,refs,fees=grade(m,list(ARMS[:2*n])+['B'])
    z=prior.analyze(m,n,rows);z.update(cases=rows,costs=fees)
    refs2=[Path(__file__),Path(trainer.__file__),Path(src.__file__),Path(prior.__file__),
          Path(prior.paired832.__file__),Path(prior.syntax.__file__),src.DOC]
    folder=OUT/m/reps
    folder.mkdir(parents=True,exist_ok=False)
    files={k:prior.write(folder/(k+'.csv'),v)for k,v in z.items()}
    print('verified',put(folder/'checked.json',dict(model=m,reps=reps,job=os.environ['SLURM_JOB_ID'],
           code={p.name:sha(p)for p in refs2},history=refs,files=files)))
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])

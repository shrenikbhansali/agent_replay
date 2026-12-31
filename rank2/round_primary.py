"""Extend the fixed 16-system schedule intervention to all original panels."""
import os,sys
from pathlib import Path
import numpy as np
from rank2 import round_fit as f
from rank2.identity_data import read,SOURCES,ROOT,sha
from rank2.identity_assess import info,strata
from rank2.identity_verify import Shared,TARGET,SEED,DRAWS,proof
from rank2.decision import save

def run():
    assert __debug__
    proof()
    base=Shared()
    parts={};cases={}
    for src in SOURCES:
        for name,(a,b) in read(src,True).items():
            assert len(a.systems)>=16
            p,names,value,draw=f.panel(a,b,base)
            assert len(p['history']['sequence'])==16
            rows={k:info(v,d) for k,v,d in zip(names,value,draw.T)}
            parts[name]=dict(task=a.task,systems=len(a.systems),groups=len(set(b.groups)),
                             judges=a.judges,statistics=rows,**p)
            cases[name]=names,value,draw
            print('passed',name,flush=True)
    assert len(parts)==30
    def average(w):
        assert all(l==names for l,v,d in cases.values())
        x=sum(w[k]*cases[k][1] for k in w)/sum(w.values())
        y=sum(w[k]*cases[k][2] for k in w)/sum(w.values())
        return {k:info(v,d) for k,v,d in zip(names,x,y.T)}
    agg={k:average(w) for k,w in strata(parts).items()}
    pins={str(q.relative_to(ROOT)):sha(q) for q in [Path(__file__).resolve(),Path(f.__file__),
                      Path(f.rounds.__file__),ROOT/'rank2/rounds_study.md',TARGET]}
    save(Path(os.environ['RANK_PRIVATE'])/'round_primary.json',dict(job=os.environ['SLURM_JOB_ID'],
          pins=pins,seed=SEED,draws=DRAWS,panels=parts,summary=agg))
    print('PASS',len(parts),len(names))
if __name__=='__main__':run()

"""Reconstruct commitments and prepare common component draws before assessment."""
import json,sys,os
from pathlib import Path
import numpy as np
from rank2.identity_data import require_locks,read,DIR,ROOT,LOCK,SOURCES,PLAN_SHA,sha
from rank2.identity_fit import decision
from rank2.mt_inference import Resampling
from rank2.decision import save
TARGET=DIR/'identity_verified.json'
DRAWS=16384
SEED=2026123161
REFIT=1024
REFIT_SEED=2026123162
def paths():
    return dict(locks={k:sha(v) for k,v in LOCK.items()},code=sha(Path(__file__)),plan=PLAN_SHA)

def verify():
    require_locks()
    ids=[set(),set()];parts={}
    refs={}
    for src in SOURCES:
        r=json.loads(LOCK[src].read_text())['panels']
        tables=read(src)
        assert set(tables)==set(r)
        for k,(a,b) in sorted(tables.items()):
            z=decision(a,b)
            ref=r[k]
            # The committed actions and orders must be exact, even for ties.
            for m in z:
                if m in ('training','means','slopes','forecast'):continue
                assert z[m]==ref[m],(k,m)
            def fitcheck(a,b):
                if isinstance(a,dict):
                    assert set(a)==set(b)
                    return max(fitcheck(a[key],b[key]) for key in a)
                if isinstance(a,list):
                    assert len(a)==len(b)
                    return max(fitcheck(i,j) for i,j in zip(a,b))
                if isinstance(a,float):return abs(a-b)
                assert a==b
                return 0.
            err=fitcheck(z,ref)
            assert err<1.e-9
            lhs=set(a.groups.tolist());rhs=set(b.groups.tolist())
            ids[0].update(lhs);ids[1].update(rhs)
            parts[k]=dict(source=src,task=a.task,history=len(lhs),assessment=len(rhs),error=float(err))
            print('verified',k,err,flush=True)
        refs[src]=len(tables)
    assert not ids[0]&ids[1] and refs==SOURCES
    root=Path(os.environ['RANK_PRIVATE'])
    inp=root/'components.json'
    save(inp,[sorted(q) for q in ids])
    z=dict(job=os.environ['SLURM_JOB_ID'],meta=paths(),counts=list(map(len,ids)),panels=parts,groups=sha(inp))
    save(root/TARGET.name,z)
    print('PASS',refs,z['counts'])

class Shared(Resampling):
    def __init__(self,history=False,short=False):
        z=proof()
        ids=json.loads((ROOT/'.bench/rank2'/z['job']/'components.json').read_text())
        self.groups=np.asarray(ids[0 if history else 1])
        assert np.array_equal(np.unique(self.groups),self.groups)
        seed=REFIT_SEED if history else SEED
        self.exp=np.random.default_rng(seed).exponential(size=(REFIT if short or history else DRAWS,len(self.groups)))

def proof():
    require_locks()
    z=json.loads(TARGET.read_text())
    assert z['meta']==paths()
    assert z['groups']==sha(ROOT/'.bench/rank2'/z['job']/'components.json')
    assert len(z['panels'])==sum(SOURCES.values())
    return z

if __name__=='__main__':verify()

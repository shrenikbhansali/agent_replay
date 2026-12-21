"""Cohort definitions and deterministic schedules. No score keys."""
from pathlib import Path
import numpy as np
from sent import digest,load,stamp,restore,ROOT,FIRST,LAST,PREFILL
import sys,os,json,hashlib

DEST=ROOT/'external/cohort-v1'
PLAN=ROOT/'notes/69_cohort_pre.md'
PANELS=7
N=50000
SEED=690813
SIZES=(7,13)
RUNS=ROOT/'runs'


def names(size):
    a='olmo'+str(size)
    return a,a+'s',a+'d'


def base(i):
    return np.arange(i*N,(i+1)*N,dtype=np.int64)


def permutation(size,i):
    return np.random.default_rng([SEED,size,i]).permutation(base(i))


def orig(x):
    return x.astype('<i8',copy=False).tobytes()


def vecsha(x):
    return hashlib.sha256(orig(x)).hexdigest()


def metadata(size):
    return DEST/('tokens_'+str(size)+'.json')


def path(size):
    return DEST/('size_'+str(size))


def tokenpath(size):
    return DEST/('tokens_'+str(size)+'.npz')


def get_tokens(size):
    meta=load(metadata(size))
    assert meta['plan']==digest(PLAN) and meta['input']==digest(DEST/'input.json')
    t=restore(tokenpath(size),meta['file'])
    assert len(t['lens'])==N*PANELS and t['lens'].min()>5 and t['lens'].max()<=512
    return t,meta


def protocol():
    for line in PLAN.read_text().splitlines():
        v=line.split()
        if len(v)==2 and len(v[0])==64:assert digest(ROOT/v[1])==v[0],v[1]


def asset(p):return digest(p/'done.json')


def signed(r,meta,files):
    required={k.name:digest(k) for k in files}
    return stamp(r/'done.json',dict(**meta,files=required))


def record(run):
    info=load(run/'done.json')
    for file,sha in info['files'].items():assert digest(run/file)==sha
    return info


def one(tag):
    p,=[q.parent for q in RUNS.glob('coh_'+tag+'_*/done.json')]
    return p,record(p)


def verify_order(y,order):
    """Independently determine the affordable prefix from all grades available."""
    costs=np.cumsum(1+2*y[order].astype(np.int64))
    assert len(order)==N
    k=int(np.searchsorted(costs,N,side='right'))
    assert k>=N//3
    spent=int(costs[k-1])
    return k,k+int(k<N and spent<N)

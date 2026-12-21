"""Frozen populations, training schedule and random streams for note 115."""
from pathlib import Path
import hashlib
import numpy as np

from euro_source import BASE,ROOT,ARCHIVE,SIG,SIDES,URL
from sent import digest,load,restore,stamp

PLAN=ROOT/'notes/115_euro_pre.md'
REPORT=ROOT/'results/euro'
PREP=BASE/'prepared.json'
LAUNCH=BASE/'launch.json'
COMMIT=BASE/'paid.json'
RESULT=BASE/'validated.json'
MODELS=('smol360','smol17','zd')
SEEDS=(11,23)
STREAMS=tuple((m,s) for m in MODELS for s in SEEDS)
TASKS=('1-4','5-9','10-19','20-30')
BANDS=((1,4),(5,9),(10,19),(20,30))
SNAPS=('current','early','middle')
STEPS=(512,32,128)
RULES=('dense','balanced','stopped','quota')
PREFIX='Which language is the following text written in? Select one letter.\nA. English\nB. French\nText: '
SUFFIX='\nAnswer:'
N=50_000
TEST=4*N
TRAIN=8192
SEED=115117
BLOCK=128
WIDTH=96


def design():
    assert digest(PLAN)=='734257bc8ad22292f02df96b0242a6b1fbee2798debbc5a468512c89c169179f'
    for line in PLAN.read_text().splitlines():
        t=line.split()
        if len(t)==2 and len(t[0])==64:assert digest(ROOT/t[1])==t[0],t


def gpu(sid):return ('h100','h200')[sid%2]
def ident(sid,band=None):
    model,seed=STREAMS[sid]
    d=dict(sid=sid,model=model,seed=seed,gpu=gpu(sid))
    if band is not None:d.update(band=band,task=TASKS[band])
    return d
def options(model):return tuple(('' if model=='zd' else ' ')+l for l in 'AB')
def codes(names):return {k:digest(ROOT/'src'/k) for k in names}
def save(path,**kw):
    with path.open('xb') as f:np.savez(f,**kw)
    return digest(path)
def path(model,part):return BASE/f'{model}_{part}.npz'
def fitname(sid):return f'eurofit_{sid}'
def trained(sid):
    run,=[p.parent for p in (ROOT/'runs').glob(f'{fitname(sid)}_*/complete.json')]
    return run
def rows(sid,band):return np.random.default_rng([SEED,2,sid,band]).permutation(N)
def idx_hash(x):return hashlib.sha256(np.asarray(x,'<i8').tobytes()).hexdigest()
def indices(seed):return np.random.default_rng([SEED,1,seed]).permutation(TRAIN)
def data(sid,part):
    prep=load(PREP)
    assert prep['plan']==digest(PLAN)
    model=STREAMS[sid][0]
    assert prep['models'][model]==digest(ROOT/f'env/{model}.json')
    return restore(path(model,part),prep['prepared'][model][str(part)])
def name(stage,sid,band):return f'euro_{stage}_{sid}_{band}'
def mask(sid,band):return BASE/f'missing_{sid}_{band}.npz'


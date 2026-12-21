"""Design, streams and signatures for matched distinct prompts in study 121."""
from pathlib import Path
import hashlib
import numpy as np
import euro
from euro import (ROOT,N,BLOCK,WIDTH,MODELS,SEEDS,STREAMS,SNAPS,STEPS,PREFIX,SUFFIX,idx_hash,
                  codes,trained,gpu,options,save,load,stamp,restore,digest)
import news
from news_source import SRC,SIG,URL

BASE=ROOT/'external/learned-v1'
SEED=121121
FEATURES=BASE/'features.json'
PLAN=ROOT/'notes/121_assisted_pre.md'
REPORT=ROOT/'results/learned'
PREP=BASE/'prepared.json'
LAUNCH=BASE/'launch.json'
COMMIT=BASE/'paid.json'
RESULT=BASE/'validated.json'
CUTS=(3,None)
TASKS=('prefix-3','full')
RULES=('fit','quota')

def design():
    assert digest(PLAN)=='f99585dffba70281f6e8a4b8a864aa6f74919a9754f0121809af7be8069acf2f'
    news.design()
    for line in PLAN.read_text().splitlines():
        tok=line.split()
        if len(tok)==2 and len(tok[0])==64:
            assert digest(ROOT/tok[1])==tok[0],tok

def ident(sid,band=None):
    d=euro.ident(sid)
    if band is not None:d.update(band=band,task=TASKS[band])
    return d

def path(model,part):return BASE/f'{model}_{part}.npz'
def name(stage,sid,band):return f'learned_{stage}_{sid}_{band}'
def mask(sid,band):return BASE/f'missing_{sid}_{band}.npz'
def rows(sid,band):return np.random.default_rng([SEED,2,sid]).permutation(N)
def sequence(sid,band):return [(sid+band+j)%2 for j in range(2)]
def data(sid,part):
    info=load(PREP)
    assert info['plan']==digest(PLAN)
    model=STREAMS[sid][0]
    return restore(path(model,part),info['prepared'][model][str(part)])
def tags(d):
    for y,l in zip(d['x'],d['length']):
        yield hashlib.sha256(np.asarray(y[:l],'<i').tobytes()).digest()

def Fmat(band):
    rec=load(FEATURES)
    assert rec['plan']==digest(PLAN)and rec['code']==digest(ROOT/'src/learned_features.py')
    return restore(BASE/'features.npz',rec['file'])[f'band{band}']

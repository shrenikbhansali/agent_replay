"""Design, streams and signatures for matched distinct prompts in study 117."""
from pathlib import Path
import hashlib
import numpy as np
import euro
from euro import (ROOT,N,BLOCK,WIDTH,MODELS,SEEDS,STREAMS,SNAPS,STEPS,PREFIX,SUFFIX,idx_hash,
                  codes,trained,gpu,options,save,load,stamp,restore,digest)
from news_source import BASE,SRC,SIG,URL

SEED=117117
PLAN=ROOT/'notes/117_news_pre.md'
REPORT=ROOT/'results/news'
PREP=BASE/'prepared.json'
LAUNCH=BASE/'launch.json'
COMMIT=BASE/'paid.json'
RESULT=BASE/'validated.json'
CUTS=(3,5,9,None)
TASKS=('prefix-3','prefix-5','prefix-9','full')
RULES=('dense','balanced','stopped','quota','one')

def design():
    assert digest(PLAN)=='35d328fa4244e3b37ee59367ea20dbf471f5ae7be37a37be725bfe5726f0ff5d'
    euro.design()
    for line in PLAN.read_text().splitlines():
        tok=line.split()
        if len(tok)==2 and len(tok[0])==64:
            assert digest(ROOT/tok[1])==tok[0],tok

def ident(sid,band=None):
    d=euro.ident(sid)
    if band is not None:d.update(band=band,task=TASKS[band])
    return d

def path(model,part):return BASE/f'{model}_{part}.npz'
def name(stage,sid,band):return f'news_{stage}_{sid}_{band}'
def mask(sid,band):return BASE/f'missing_{sid}_{band}.npz'
def rows(sid,band):return np.random.default_rng([SEED,2,sid]).permutation(N)
def sequence(sid,band):return [(sid+6*band+j)%5 for j in range(5)]
def data(sid,part):
    info=load(PREP)
    assert info['plan']==digest(PLAN)
    model=STREAMS[sid][0]
    return restore(path(model,part),info['prepared'][model][str(part)])
def tags(d):
    for y,l in zip(d['x'],d['length']):
        yield hashlib.sha256(np.asarray(y[:l],'<i').tobytes()).digest()

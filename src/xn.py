"""Frozen metadata and RNG streams for XNLI study 107."""
from pathlib import Path
import numpy as np
from sent import ROOT,digest,stamp,load,restore
import hashlib,json,string

BASE=ROOT/'external/xnli-v1'
PLAN=ROOT/'notes/107_xnli_pre.md'
REPORT=ROOT/'results/xnli'
RAW=BASE/'XNLI-1.0.zip'
SHA='4ba1d5e1afdb7161f0f23c66dc787802ccfa8a25a3ddd3b165a35e50df346ab1'
N=50_000
SEED=107117
BATCH=64
WIDTH=256
TASKS=('language','nli')
ARMS=('mixed','stopped','quota','groups')
LANGS='ar el en es fr hi ru th ur zh'.split()
GENRES=sorted('facetoface telephone oup fiction travel government nineeleven letters slate verbatim'.split())
LABELS=(['Arabic','Greek','English','Spanish','French','Hindi','Russian','Thai','Urdu','Chinese'],
        ['entailment','neutral','contradiction'])
PROMPTS=('Which language are the premise and hypothesis written in? Choose one letter.',
         'Does the premise entail the hypothesis, leave it undetermined (neutral), or contradict it? Choose one letter.')
PREFILL='The correct answer is'
STREAMS=tuple((size,task) for size in (1,7,13) for task in (0,1))
PREP=BASE/'prepared.json'
SETUP=BASE/'launch.json'
COMMIT=BASE/'committed.json'
FINISHED=BASE/'validated.json'
CODE=('xn.py','xn_prepare.py','xn_method.py','xn_worker.py','xn_stage.py','sent.py',
      'stopped_audit.py','three_round.py','stopped_ci.py','stop_ci.py','stop_cdf.cpp','lmcore.py')
PHASES=('paid','validation')


def check_plan():
    for line in PLAN.read_text().splitlines():
        t=line.split()
        if len(t)==2 and len(t[0])==64:assert digest(ROOT/t[1])==t[0],t

def gpu(sid):return ('h100','h200')[sid%2]
def names(size):return tuple('olmo'+str(size)+s for s in ('','s','d'))
def label(phase,sid,part):return f'xn_{phase}_{sid}_{part}'
def sign(phase):return SETUP if phase=='paid' else COMMIT
def path(task):return BASE/(TASKS[task]+'.npz')
def inputs(task):return restore(path(task),load(PREP)['tokens'][str(task)])
def indices():return np.random.default_rng([SEED,0]).permutation(5010)[:5000]
def order(sid):return np.random.default_rng([SEED,1,sid]).permutation(N)
def order_hash(v):return hashlib.sha256(np.asarray(v,dtype='<i8').tobytes()).hexdigest()
def prefix(task):
    return PROMPTS[task]+'\n'+'\n'.join(f'{string.ascii_uppercase[i]}. {x}' for i,x in enumerate(LABELS[task]))+'\nPremise: '
def identifier(sid):
    size,task=STREAMS[sid]
    return dict(sid=sid,size=size,task=TASKS[task],gpu=gpu(sid))
def save(path,**values):
    with path.open('xb') as f:np.savez(f,**values)
    return digest(path)
def validation(sid,slot):return BASE/f'validation_{sid}_{slot}.npz'
def labels(task):
    return restore(BASE/'keys.npz',load(PREP)['keys'])['t'+str(task)]

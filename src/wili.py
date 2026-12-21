"""WiLI study definitions. Outcome-free public settings and file checks."""
from sent import ROOT,digest,stamp,restore,load
from pathlib import Path
import numpy as np
import hashlib,json,gzip

BASE=ROOT/'external/wili-v1'
NOTE=ROOT/'notes/82_wili_pre.md'
ARCHIVE=BASE/'wili-2018.zip'
MODELS=('olmo1','olmo7','olmo13')
TASKS=('english','random2','similar2','random8')
N=29375
TOTAL=N*len(TASKS)
CAL=1024
BLOCK=64
WIDTH=256
EXCERPT=112
AFFIX='The correct answer is'
QUESTION='Which language is this passage written in? Choose the best option and reply with just its letter.\n\nPassage:\n'
LETTERS='ABCDEFGH'
SEED=820591
ASSETS=['tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.json','merges.txt']
CODE=['wili.py','wili_worker.py','lmcore.py','sent.py']
SEAL=BASE/'calibrate.json'
LAUNCH=BASE/'launch.json'


def protocol():
    for line in NOTE.read_text().splitlines():
        pair=line.split()
        if len(pair)==2 and len(pair[0])==64:
            assert digest(ROOT/pair[1])==pair[0],pair


def np_key(x):
    return hashlib.sha256(np.asarray(x,dtype='<i8').tobytes()).hexdigest()


def table(t):
    assert 0<=t<len(TASKS)
    return slice(t*N,(t+1)*N)


def prefix(t):
    return BASE/(f'round_{t}' if t<5 else 'validation')


def ref(t):
    if t==0:return SEAL
    return prefix(t).with_suffix('.json')


def worker(t,side,part):
    return f'wili_w{t}_s{side}_p{part}'


def data():
    root=load(BASE/'tokens.json')
    assert root['input']==digest(BASE/'inputs.json')
    z=restore(BASE/'tokens.npz',root['file'])
    assert z['x'].shape==(TOTAL+CAL,WIDTH)
    assert z['length'].min()>0 and z['length'].max()<=WIDTH
    return root,z

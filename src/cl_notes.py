"""Shared constants for the free-text preference experiment. No task keys are loaded here."""
from cl_delta import ROOT,sha,fp
from pathlib import Path
import json
from itertools import product
from functools import lru_cache

OUT=ROOT/'results/cl'
FOLDER=OUT/'notes_feed'
SEEDS=(401,433,461,499,523,557)
B=32
STEPS=192
STAGES=('initial','steady','shuffle','familiar','permuted')
PARENT={'steady':'initial','shuffle':'initial','familiar':'shuffle','permuted':'shuffle'}
PHASES=('A','B','C')
PHASE=dict(zip(STAGES,'ABBCC'))
PAIRS=(('initial0','initial1'),('steady','shuffle'),('familiar','permuted'))
PROOF=FOLDER/'proof.json'
def loads(p):return json.loads(p.read_text())
def compact(v):return json.dumps(v,separators=(',',':'),ensure_ascii=False)
def record(p,v):
    p.parent.mkdir(exist_ok=True,parents=True)
    val=compact(v)
    if p.exists():assert p.read_text()==val,p
    else:p.write_text(val)
    return sha(p)
def stream(k,h):
    assert not k=='initial' or h in (0,1)
    return k+str(h) if k=='initial'else k
def path(s,k,h=None):return FOLDER/str(s)/(stream(k,h)+'.json')
def fetch(s,k,h=None):
    f=path(s,k,h)
    assert sha(f)==loads(PROOF)[str(s)]['files'][f.name]
    return loads(f)
def trial(m,s,h,k):return f'notes_{m}_{s}_{h}_{k}'
def folder(m,s,h,k):
    f,=ROOT.glob(f'runs/{trial(m,s,h,k)}_*/complete.json')
    return f.parent
def pairs(s):
    prompts=fetch(s,'probes')
    bank=fetch(s,'bank')
    return [(p,a)for p in prompts for a in bank]
def test_index():
    return list(product(PHASES,range(5),range(B)))

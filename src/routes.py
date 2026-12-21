"""Versioned routing from one recorded action. See route_prepare.py for the separate data construction."""
from pathlib import Path
import gzip
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'external'/'routes-v1'
LETTERS='ABCDEFGHIJKLMNOPQRSTUVWXYZ'
Q=3
STATES=('review','pending','new')
ARMS=('static','observed','ipw','mixed','paired','partial','fine','uniform')
SINGLE=('static','observed','ipw','partial','uniform')
STRUCTURED=('partial','fine','uniform')
COLS={'clinc':15,'bank':11}


def read_file(dataset,split,seed):
    src=DATA/dataset/(f'train_{seed}' if split=='train' else 'test')
    check=json.loads((src/'hashes.json').read_text())
    assert hashlib.sha256((src/'log.jsonl.gz').read_bytes()).hexdigest()==check['log.jsonl.gz']
    with gzip.open(src/'log.jsonl.gz','rt') as f: log=[json.loads(v) for v in f]
    return src,log


def read_gold(src):
    # Only used in explicit two-answer and fine-label arms and standalone evaluation.
    path=src/'gold.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((src/'hashes.json').read_text())[path.name]
    return np.load(path,allow_pickle=False)


def governing(x,branch):
    return x['prior'] if branch==0 or x['role']=='review' else x['active']


def intent_prompt(x,style='normal'):
    table=list(enumerate(x['catalog']))
    if style=='reverse':table=table[::-1]
    body='\n'.join(f"{LETTERS[i]} {name.replace('_',' ')}" for i,name in table)
    return ('Identify the kind of service request.\n'+body+'\nCustomer: '+x['text']+
            '\nReply with the matching letter. Answer:')


def prompt(x,branch,static=False,style='normal'):
    left=x['prior'];right=left if branch==0 else x['active']
    if static:left=right=governing(x,branch)
    titles='Intent | Original | Current'
    if style=='reverse':
        left,right=right,left
        titles='Intent | Current | Original'
    desc=('Assign the customer request to queue A, B or C. A review uses the original queue. '
          'A pending or new request uses the current queue.')
    table='\n'.join(f"{label.replace('_',' ')} | {LETTERS[a]} | {LETTERS[b]}"
                     for label,a,b in zip(x['catalog'],left,right))
    return (desc+'\n'+titles+'\n'+table+'\nCustomer: '+x['text']+
            '\nRequest type: '+x['role']+'. Reply with one queue letter. Answer:')


def score(p,gold,roles):
    assert p.shape==(len(gold),2,Q)
    assert (p>=0).all() and (p<=1+1e-6).all() and np.allclose(p.sum(-1),1,atol=1e-5)
    top=p.argmax(-1)
    ok=top==gold
    same=gold[:,0]==gold[:,1]
    both=ok.all(-1)
    review=np.asarray(roles)=='review'
    assert same[review].all()
    out=dict(n=len(p),nflip=int((~same).sum()),S=ok[:,0].mean(),E=ok[:,1].mean(),both=both.mean(),
             F=both[~same].mean(),R=both[same].mean(),review=both[review].mean(),
             unchanged_live=both[same&~review].mean(),changed_post=ok[~same,1].mean(),
             changed_pre=ok[~same,0].mean(),false_change=(top[same,0]!=top[same,1]).mean(),
             missed_change=(top[~same,0]==top[~same,1]).mean(),
             p_old_after_change=(top[~same,1]==gold[~same,0]).mean(),
             brier=((p-np.eye(Q)[gold])**2).sum(-1).mean())
    for k in ('new','pending'):out[k]=both[(~same)&(np.array(roles)==k)].mean()
    return {k:float(v) for k,v in out.items()}

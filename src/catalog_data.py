"""Inputs for the table-pricing agent. Public question and action interface, plus its own bank."""
import json,hashlib,re
from pathlib import Path
import numpy as np
from schema_public import OUT,public,prompt
from skill_nouns import ROOT
DST=OUT/'catalog263'
def read(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def foldmap():return read(DST/'242_sources.json')['folds']
def tagpath(key):
    return DST/(key+'.json')
def sources(mode):
    if mode=='scramble':mode='cycle'
    if mode in ('forward','backward','forward0','reverse0'):
        prefix=mode.replace('backward','reverse')
        if prefix[-1].isdigit():return ['260_'+prefix]
        return ['260_'+prefix+z for z in '01']
    return ['242_'+mode]
def verified(mode,fold,closed=False):
    groups=foldmap()
    out=[];hashes={};visits=0
    for key in sources(mode):
        source=tagpath(key)
        h=sha(source)
        code,arm=key.split('_',1)
        assert read(DST/(code+'_sources.json'))['hashes'][arm]==h
        hashes[key]=h
        for r in read(source):
            if groups[r['db']]==fold:continue
            if code=='242':assert r['fold']==groups[r['db']]
            visits+=1
            if r['closed'if closed else 'correct']:
                out.append(r)
    assert out and all(groups[x['db']]!=fold and x['status']=='ok'and x['table']for x in out)
    return out,visits,hashes
def inputs(fold):
    tasks=read(public('questions'))
    valid={k:x for k,x in tasks.items()if foldmap_cached(fold,k)}
    texts=[];spans=[];dbs=[]
    for name,d in valid.items():
        dbs.append(name)
        u=d['tasks'];v=d['actions']
        spans.append([len(texts),len(u),len(v)])
        texts.extend(prompt(q,t,0,'questions')for q in u for t in v)
    return texts,dbs,spans
from functools import lru_cache
@lru_cache(None)
def allfolds():return foldmap()
def foldmap_cached(fold,key):
    return allfolds().get(key,-1)==fold
def sample(examples,n,seed,scramble=False):
    yes=[];no=[]
    rng=np.random.default_rng(seed)
    for i,r in enumerate(examples):
        truth=set(r['table'])
        if scramble:truth=set(rng.permutation(len(r['names']))[:len(truth)])
        for j in range(len(r['names'])):
            (yes if j in truth else no).append((i,j))
    sample=np.empty((n,2),int)
    for k,pool in enumerate([no,yes]):
        ids=rng.integers(len(pool),size=n//2)
        sample[k::2]=np.array(pool)[ids]
    return sample
def readable(examples,take):
    return [prompt(examples[i]['q'],examples[i]['names'][j],0,'questions')for i,j in take]

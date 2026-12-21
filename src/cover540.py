"""Rehearse small parts of the learned procedure. Reuse 535 training and 536 live scoring."""
import sqlite3, os, sys, functools, collections
import practice535 as t
import read536 as test
from practice535 import ROOT, Path, sha, hx, load, put, BUDGET, NS
PLAN=ROOT/'notes/540_pre.md'
OUT=ROOT/'results/program/540'
VAR={v:(q,i==0)for q,pair in [(1,'DL'),(4,'KJ'),(12,'SV')]for i,v in enumerate(pair)}
orig_select,orig_files,orig_out=t.select,t.files,t.OUT

@functools.lru_cache(maxsize=1)
def groups():
    bins={}
    for d in BUDGET:
        _,doc=t.archive(d)
        for r in doc['results']:
            if not r['fired']:continue
            i,j=r['i'],r['j']
            s=doc['oof'][doc['fold'][i]][r['prediction']['index']]['selector']
            k=f'{d}/{i}/{j}'
            assert k not in bins
            bins[k]=s
    return bins
def files(m):return [Path(__file__),PLAN,*orig_files(m)]
def replace(a,index):
    quota,balanced=VAR[a.v]
    bins=groups()
    assert set(bins)=={k for k,r in index.items()if r['f']}
    who=lambda k:hx([a.seed,'select',k])
    base=orig_select(NS(v='R',seed=a.seed),index)
    selected={};changes={}
    for d,keys in base.items():
        pool=sorted((k for k in bins if index[k]['d']==d),key=who)
        take=[];seen=collections.Counter()
        for k in pool:
            s=bins[k]
            if seen[s]<quota:take.append(k)
            seen[s]+=1
        n=len(take)
        assert 0<n<len(keys)and n==sum(min(count,quota)for count in seen.values())
        if not balanced:take=pool[:n]
        changes.update(zip(keys[-n:],take))
        selected[d]=keys[:-n]+take
        assert len(set(selected[d]))==BUDGET[d]
    return base,selected,changes
def select(a,index):return replace(a,index)[1]
def ordered(a,base):
    order=[]
    for i in range(a.passes):
        keys=sorted(sum(list(base.values()),[]),key=lambda k:hx([a.seed,'practice',i,k]))
        order.extend(keys[z:z+a.batch]for z in range(0,len(keys),a.batch))
    return order
def plan(a,index):
    base,_,swap=replace(a,index)
    return [[swap.get(k,k)for k in row]for row in ordered(a,base)]
def setup():
    t.OUT=OUT;t.ARMS=test.core.ARMS=tuple(VAR)
    t.files=files;t.select=select;t.plan=plan
def audit(m,draw):
    source=orig_out/f'{m}_{draw}.json'
    ref=load(source)
    assert ref['pins']=={p.name:sha(p)for p in orig_files(m)}
    tr=t.tokenizer(m)
    data,index=t.examples(tr)
    assert (hx(index),hx(data))==(ref['index'],ref['data'])
    out={};pairs={};removed={};hist={}
    for v,(q,b)in VAR.items():
        a=t.opts(m,v,draw)
        base,use,changes=replace(a,index)
        old=ordered(a,base)
        assert hx(old)==ref['arms']['R']['order']
        chosen=plan(a,index)
        out[v]=t.stats(a,data,index)
        assert out[v]['order']==hx(chosen)and len(chosen)==out[v]['steps']==132
        assert collections.Counter(k for row in chosen for k in row)==collections.Counter(sum(list(use.values()),[])*a.passes)
        assert sum(i!=j for before,after in zip(old,chosen)for i,j in zip(before,after))==len(changes)*a.passes
        removed[v]=hx(list(changes))
        assert removed[v]==pairs.setdefault(q,removed[v])
        hist[v]={d:dict(collections.Counter(groups()[k]for k in keys if k in groups()))for d,keys in use.items()}
        print(v,[out[v]['by'][d]['covered']for d in BUDGET],out[v]['cost'],hist[v]['shop'],flush=True)
    print('done',put(OUT/f'{m}_{draw}.json',dict(pins={p.name:sha(p)for p in files(m)},source=sha(source),
        index=hx(index),data=hx(data),arms=out,removed=removed,hist=hist,job=os.environ['SLURM_JOB_ID'])))
def entry(mode,*args):
    setup()
    if mode=='audit':return audit(*args)
    if mode=='fit':return t.run(*args)
    assert args[2+(mode=='grade')]in VAR
    return test.entry(mode,*args)
if __name__=='__main__':
    os.umask(0o077);entry(*sys.argv[1:])

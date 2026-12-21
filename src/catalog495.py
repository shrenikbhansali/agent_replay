"""Lock training-only sources and shared exclusions before examining utterances or targets."""
import agent_signals
from drafts import public,HOME,sha,read,write,hashed,ROOT
from collections import Counter
from pathlib import Path
import json,os,math,sys
BASE=ROOT/'external/cl-data/dialog495';OUT=ROOT/'results/program/495';DOC=OUT/'catalog.json'
SETS=('sparc','cosql')
def files():
    return [Path(__file__),ROOT/'src/get495.py',ROOT/'notes/495_pre.md',ROOT/'notes/495_split.md',HOME/'manifest.json',
        ROOT/'src/drafts.py']+[BASE/(k+'.source.json')for k in SETS]
def pins():return {p.name:sha(p)for p in files()}
def source(k):
    assert k in SETS
    d=read(BASE/(k+'.source.json'));p=BASE/(k+'_train.json')
    assert sha(p)==d['digest']and p.stat().st_size==d['size']
    assert d['mirror'].endswith('/'+('train.json'if k=='sparc'else'sql_state_tracking/cosql_train.json'))
    return read(p)
def split():
    v=public();w=v['work'];taken={};included={};count={}
    for t in ('stream','dev'):
        group=sorted({w[u]['db']for u in v[t]},key=lambda s:hashed('495|db|'+s))
        lim=math.ceil(len(group)*.2)
        assert not set(taken).intersection(group)
        taken.update({s:t for s in group});included.update({s:t for s in group[lim:]})
        count[t]=dict(original=len(group),reserved=lim,retained=len(group)-lim)
    return included,{s:t for s,t in taken.items()if s not in included},count
def load():
    x=read(DOC);assert x['files']==pins()and x['keep']==split()[0]
    return x
def rows(k,candidate):
    for i,r in enumerate(source(k)):
        db=r['database_id']
        if db in candidate:yield i,r
def run():
    keep,excluded,count=split()
    print('database split',count,flush=True)
    report={}
    for k in SETS:
        n=0;used=set();unmatched=set();groups=Counter();keys=Counter();types=Counter();turns=Counter();structures=Counter()
        data=source(k)
        for r in data:
            db=r['database_id']
            if db in excluded:continue
            if db not in keep:unmatched.add(db);continue
            used.add(db);n+=1;groups[keep[db]]+=1
            keys.update(r.keys());turns[str(len(r['interaction']))]+=1
            for u in r['interaction']:
                structures.update(u.keys())
                types.update(a+'_'+type(b).__name__ for a,b in u.items())
        report[k]=dict(total=len(data),eligible=n,num_db=len(used),unmatched_databases=len(unmatched),
                       strata=groups,keys=keys,turns=turns,types=types,record_fields=structures)
        print(k,report[k],flush=True)
    print(write(DOC,dict(files=pins(),keep=keep,excluded=hashed(json.dumps(excluded,sort_keys=True)),counts=count,report=report)))
if __name__=='__main__':
    os.umask(0o077);run()

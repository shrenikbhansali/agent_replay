"""Recover observable histories, with exact checks against the 1166 receipts."""
import sqlite3, os, json, sys, collections
from pathlib import Path
import stream1166 as st
from stream1166 import s,h,ROOT,put,sha,hx
from compare1154 import read,load
OUT=ROOT/'results/program/1167'
INDEX=st.OUT/'paired.json'
PLAN=ROOT/'notes/1167_pre.md'

def pins():
    return {str(f.relative_to(ROOT)):sha(f) for f in [
        Path(__file__),INDEX,PLAN,st.LOCK,st.PLAN,h.FILE,h.PROOF,
        Path(st.__file__),Path(s.__file__),Path(h.__file__)]}

def sources(j):
    ref=load(INDEX)
    assert ref['lock']==sha(st.LOCK) and ref['plan']==sha(st.PLAN)
    info=ref['runs'][j]
    d=st.OUT/j
    assert info['check']==sha(d/'checked.json')
    check=load(d/'checked.json')
    assert check['job']==j and check['receipt']==sha(d/'complete.json')
    assert check['digests']['trace.jsonl']==sha(d/'trace.jsonl')
    data=read(d/'trace.jsonl')
    assert s.metrics(data)==check['metrics']==info['metrics']
    return info,data

def replay(env,keys,refs):
    state=env.reset(keys)
    histories=[[] for _ in keys]
    for i,k in enumerate(keys):
        assert (hx(k),*h.parts(k))==(refs[i]['key'],refs[i]['family'],refs[i]['room'])
    for t in range(50):
        live=[i for i,v in state.items() if not v[-1]]
        if not live:break
        act={i:refs[i]['steps'][t]['cmd'] for i in live}
        for i in live:
            x=refs[i]['steps'][t]
            assert x['before']==hx(state[i]) and (x['cmd']in state[i][1])==x['legal']
            histories[i].append(dict(obs=state[i][0],menu=state[i][1],cmd=act[i]))
        nxt=env.step(act)
        assert set(nxt)==set(live)
        for i in live:
            assert refs[i]['steps'][t]['after']==hx(nxt[i])
            state[i]=nxt[i]
    for i,r in enumerate(refs):
        assert len(histories[i])==len(r['steps']) and bool(state[i][-1])==r['win']
        yield dict(key=r['key'],room=r['room'],family=r['family'],win=r['win'],steps=histories[i],terminal=hx(state[i]))

def eligible(row,dedup=False):
    seen=set()
    for i,x in enumerate(row['steps']):
        if x['cmd'] not in x['menu']:continue
        key=(x['obs'],tuple(x['menu']),x['cmd'])
        if dedup and key in seen:continue
        seen.add(key)
        yield i

def stats(data):
    wins=[r for r in data if r['win']]
    return dict(tasks=len(data),successes=len(wins),all_commands=sum(len(z['steps'])for z in data),
        commands=sum(len(z['steps']) for z in wins),legal=sum(len(list(eligible(z)))for z in wins),
        dedup=sum(len(list(eligible(z,True)))for z in wins),covered=sum(bool(list(eligible(z))) for z in wins))

def recover(j):
    info,ref=sources(j);keys,assignment=st.design()
    assert load(st.LOCK)==assignment
    d=OUT/os.environ['SLURM_JOB_ID'];d.mkdir(parents=True)
    with h.pool(3,keys) as env,(d/'history.jsonl').open('x')as f:
        for t in range(0,120,40):
            for r in replay(env,keys[t:t+40],ref[t:t+40]):
                print(json.dumps(r,separators=(',',':')),file=f)
            f.flush();print(j,t+40,flush=True)
    hist=read(d/'history.jsonl')
    counts=stats(hist)
    assert all(counts[k]==v for k,v in info['archive'].items())
    assert counts['all_commands']==info['metrics']['actions'] and counts['covered']==counts['successes']
    rec=dict(job=d.name,collector=j,pins=pins(),source=info['check'],stats=counts,history=sha(d/'history.jsonl'))
    put(d/'checked.json',rec);print(j,counts)

def open_history(j,job):
    d=OUT/job
    rec=load(d/'checked.json')
    assert rec['job']==job and rec['collector']==j and rec['pins']==pins()
    assert rec['history']==sha(d/'history.jsonl') and rec['source']==sha(st.OUT/j/'checked.json')
    data=read(d/'history.jsonl')
    assert stats(data)==rec['stats'] and [r['key']for r in data]==load(st.LOCK)['starts']
    return data

def index(jobs):
    collectors={};record=load(INDEX)
    for job in jobs:
        q=OUT/job/'checked.json'; rec=load(q);j=rec['collector']
        assert j not in collectors
        rr=open_history(j,job)
        collectors[j]=dict(job=job,proof=sha(q),source=record['runs'][j]['check'],stats=stats(rr))
    assert set(collectors)==set(record['runs'])
    return dict(pins=pins(),archives=collectors)

if __name__=='__main__':
    if sys.argv[1]=='index':
        summary=index(sys.argv[2:])
        print(put(OUT/'index.json',summary))
    else:recover(sys.argv[1])

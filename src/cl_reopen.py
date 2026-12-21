"""Create post-update practice from latest blank log, service contract and zero private labels."""
from cl_alias import request,assignment,names,roll,fp,ROOT,sha,SEEDS,load
from collections import defaultdict,Counter
from functools import lru_cache
import csv
PLAN=ROOT/'results/cl/reopen_feed'
MANIFEST=PLAN/'checks.csv'
TYPES=('nondefault','unrelated','agreement','uniform','plain')
PRIMARY=256
STEPS=(64,128,PRIMARY,512)
NB=16
SAMPLES=128
def script(log,kind):
    """Only service, utterance and ordinary action are visible. Seed comes from public data."""
    assert kind in TYPES
    seed=fp(log)
    rng=roll('latest log request draw',seed)
    sets=defaultdict(list)
    for q in log:
        assert set(q)=={'en','g','y'}
        sets[q['g']].append(q)
    assert len(sets)==2 and all(len(items)==384 for items in sets.values())
    cohort=[]
    for k,t in sorted(sets.items()):cohort.extend(rng.sample(t,SAMPLES))
    rows=[]
    for cycle in range(8):
        cur=[]
        for idx,t in enumerate(cohort):
            r=roll('practice display',seed,idx,cycle)
            g,y=t['g'],t['y']
            live=assignment(g,r)
            review=assignment(g,r)
            other=assignment(g^1,r)
            negative=assignment(g^1,r)
            u=r.randrange(3)
            v=(y+r.choice([1,2]))%3
            win=dict(nondefault=v,uniform=u,agreement=y,plain=y,unrelated=y)[kind]
            board=negative if kind=='unrelated'else[(key,win)for key,_ in live]
            for tag,role,sheet,a in [
                ('blank','live',[],y),('review','review',review,y),
                ('negative','live',other,y),('practice','live',board,win)]:
                if kind=='plain':role,sheet='live',[]
                cur.append((request(t,sheet,role),a,idx,role,tag))
        roll('new mix',seed,cycle).shuffle(cur)
        assert len(cur)==64*NB
        rows.extend(cur)
    return rows
def logpath(s):return PLAN/f'current_{s}.json'
@lru_cache(None)
def rows(s,k):return script(load(logpath(s)),k)
def spec(s,k):
    a,=[x for x in csv.DictReader(open(MANIFEST))if x['arm']==k and int(x['seed'])==s]
    assert a['file']==sha(logpath(s))and a['train']==fp(rows(s,k))
    return a
def runname(m,s,h,k):return f'reopen_{m}_{s}_{h}_{k}'
def locate(m,s,h,k):
    x,=ROOT.glob(f'runs/{runname(m,s,h,k)}_*/complete.json')
    return x.parent

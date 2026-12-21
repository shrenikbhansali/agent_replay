"""Checkpoint the study 102 eight-row LP one group at a time."""
from itertools import combinations
from pathlib import Path
import time,csv,sys,json
import stats_io as io
import tail_game as g

ROOT=g.ROOT/'split'
CASES=[[*range(5)],[*range(6)],*map(list,combinations(range(6),2))]
SOLVE=g.linprog

def run_ipm(*args,**kw):
    kw['method']='highs-ipm'
    kw['options'].update(ipm_optimality_tolerance=2e-9,time_limit=800,threads=1)
    return SOLVE(*args,**kw)

def path(k):return ROOT/f'case_{k}.json'

def read(k):return json.loads(path(k).read_text())

def solve(ids):
    ROOT.mkdir(exist_ok=True)
    g.linprog=run_ipm
    shape=g.Game(8,4,1)
    terms=[g.terminal(shape,t)for t in g.TASKS]
    print('states/actions',shape.I,shape.J,shape.L)
    for k in ids:
        if path(k).exists():continue
        idx=([k]if k<6 else CASES[k-6])
        single=k<6
        if not single:base=[read(i)for i in idx]
        scale=[1.] if single else [r['hi']for r in base]
        tasks=[terms[i]for i in idx]
        start=time.monotonic()
        sol=g.solve(shape,tasks,scale)
        label=' '.join(t.label for t in tasks)
        r=dict(n=8,W=1,b=4,kind='single' if single else 'reuse',tasks=label,**sol,
               states=shape.I,edges=shape.J,terminal=shape.L,tables=len(shape.tables),seconds=time.monotonic()-start)
        if not single:
            r['lo_ratio']=max(1.,r['lo'])
            r['hi_ratio']=r['hi']*max(t['hi']/t['lo']for t in base)
            assert r['hi_ratio']>=1-1e-7
        print(k,label,r['lo'],r['hi'],r['seconds'],flush=True)
        with path(k).open('x') as f:json.dump(r,f,indent=2,default=lambda t:t.item())

def combine():
    rows=[read(k)for k in range(23)]
    for i in range(4):assert rows[i]['hi']+5e-6>=rows[i+1]['lo']
    assert len(set(r['tasks']for r in rows))==23
    assert not (g.ROOT/'game_8_1_4.csv').exists()
    io.write('confidence/game_8_1_4.csv',rows)
    print('verified',len(rows),'max budget gap',max(v['gap']for v in rows))

if __name__=='__main__':
    if sys.argv[1:] == ['combine']:combine()
    else:solve(map(int,sys.argv[1:]))


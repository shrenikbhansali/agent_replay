"""Public exercises and validity sets with optional unchanged-service rehearsal."""
import cl_reopen as plain
from cl_reopen import fp,sha,request,roll,ROOT,SEEDS,names,load,logpath
from functools import lru_cache
from itertools import permutations
import csv
import numpy as np
TYPES=('anchor','sequence','marginal','confidence','solo')
PLAN=ROOT/'results/cl/contract_feed'
PROOF=PLAN/'contract_manifest.csv'
STEPS=(128,256)
NB=16
def logA(s):return PLAN/f'log_{s}.json'
def size(k):return 16 if k=='solo'else 32
def name(m,s,h,k):return f'contract_{m}_{s}_{h}_{k}'
def locate(m,s,h,k):
    x,=ROOT.glob(f'runs/{name(m,s,h,k)}_*/complete.json')
    return x.parent
def spec(s,k):
    row,=[z for z in csv.DictReader(open(PROOF))if int(z['seed'])==s and z['arm']==k]
    assert row['logB']==sha(logpath(s))
    if k!='solo':assert row['logA']==sha(logA(s))
    return row
def grouped(log):
    """Generate 2 x 256 groups. Only recent log fields g, en and y are given."""
    template=plain.script(log,'nondefault')
    requests={j:x for x,y,j,r,t in template[:1024]if t=='blank'}
    q={request(t,[],'live'):t for t in log}
    assert len(requests)==256
    rng=roll('consistency 186',fp(log))
    rows=[];books=[]
    for epoch in range(2):
        for j in rng.sample(range(256),256):
            t=q[requests[j]];g=t['g']
            entries=rng.sample(names(g),4)
            columns=rng.sample(list(permutations(range(3))),4)
            triple=list(zip(*columns))
            rows.append((requests[j],t['y'],j,'live','blank'))
            for values in triple:
                menu=list(zip(entries,values))
                rows.append((request(t,menu,'live'),-1,j,'live','joint'))
            books.append(triple)
    return rows,np.asarray(books,dtype=np.int64).reshape(128,4,3,4)
@lru_cache(None)
def exercises(s,k):
    assert k in TYPES
    b=plain.rows(s,'nondefault')
    u2,books=grouped(load(logpath(s)))
    u=b[:2048]+(b[2048:4096]if k=='anchor'else u2)
    if k=='solo':return u,books
    a=load(logA(s));assert len(a)==9216
    background=roll('contract anchor',fp(a)).sample(a,4096)
    return [v for i in range(0,4096,16)for v in u[i:i+16]+background[i:i+16]],books

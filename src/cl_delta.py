"""Sparse exceptions on actual customer language. Deterministic generator and analytic controls."""
from pathlib import Path
import hashlib, json, random
from collections import Counter
from functools import lru_cache
import numpy as np
import routes

ROOT=Path(__file__).resolve().parents[1]
SEEDS=(11,23,47)
N=768
B=16
DSETS=('clinc','bank')
COHORTS=('old','new')
VIEWS=('default','listed','change','other','review')
ACTIONS='ABC'
PLANS=('warm','empty','other','mixed','confirm')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fp(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode()).hexdigest()
def roll(*parts):
    return random.Random('cl-delta-v1-'+repr(parts))
def balanced(r,n):
    vals=list(range(3));r.shuffle(vals)
    v=[vals[i%3] for i in range(n)];r.shuffle(v)
    return v
def policy(ds,seed):
    assert ds in DSETS
    root=routes.DATA/ds
    groups=json.loads((root/'split.json').read_text())['groups']
    cohort=list(range(len(groups)))
    roll(ds,seed,'groups').shuffle(cohort)
    old=set(cohort[:len(cohort)//2])
    return [dict(group=g,labels=v,cohort=COHORTS[int(g not in old)],
                 mapping=balanced(roll(ds,seed,'default',g),len(v))) for g,v in enumerate(groups)]

@lru_cache(None)
def raw(ds,split):
    # The old simulated policies in the source log are ignored. No latent training field enters a prompt.
    src,log=routes.read_file(ds,split,11 if split=='train'else 0)
    with routes.read_gold(src)as g:intents=g['z'].tolist()
    assert len(log)==len(intents)
    return [(v['uid'],v['group'],v['text'],j)for v,j in zip(log,intents)]
def data(ds,seed,cohort,split):
    m=policy(ds,seed)
    return [(uid,text,m[g],z)for uid,g,text,z in raw(ds,split) if m[g]['cohort']==cohort]
def default(x):return x[2]['mapping'][x[3]]
def wording(z):return z.replace('_',' ')
def prompt(x,role,board):
    name=wording
    table='\n'.join(name(x[2]['labels'][i])+' -> '+ACTIONS[y] for i,y in board) if board else '(none)'
    return ('Route to A, B or C. For live requests, use the temporary assignment if listed and the usual route otherwise. '
         'For a review, keep the usual route.\nService: '+x[0].split('-')[0]+' '+str(x[2]['group'])+
         '\nTemporary assignments:\n'+table+'\nCustomer: '+x[1]+'\nCase: '+role+'. Route:')
def act(x,role,board):
    return default(x) if role=='review' else dict(board).get(x[3],default(x))

def worlds(x,r):
    n=len(x[2]['labels']);z=x[3];y=default(x)
    choices=r.sample([i for i in range(n)if i!=z],4)
    other=[(i,(x[2]['mapping'][i]+r.choice([1,2]))%3)for i in choices]
    j=r.randrange(4)
    listed=other.copy();listed[j]=(z,y)
    change=other.copy();change[j]=(z,(y+r.choice([1,2]))%3)
    return dict(default=[],listed=listed,change=change,other=other,review=change)

def training(ds,seed,plan,steps=N):
    assert plan in PLANS
    c='old'if plan=='warm'else'new'
    pool=data(ds,seed,c,'train')
    stream=roll(ds,seed,c,'train')
    series=[]
    while len(series)<steps*B:
        stream.shuffle(pool)
        series+=pool
    series=series[:steps*B]
    rows=[]
    r=roll(ds,seed,c,'worlds')
    for idx,x in enumerate(series):
        b=idx%B
        role='review'if b in (3,7,11,15) else 'live'
        view='default'if b<8 else 'other' if b<12 else 'review' if b==15 else 'change'
        if plan=='empty':view='default'
        if plan=='other'and b>=8:view='other'
        if plan=='confirm'and b>=12:view='listed'
        w=worlds(x,r)
        board=w[view]
        y=act(x,role,board)
        assert (y!=default(x))==(view=='change')
        rows.append((prompt(x,role,board),y,x[0],role,view))
    return rows

def stream(ds,seed,plan,replay=0,steps=N):
    rows=training(ds,seed,plan,steps=steps)
    if not replay:return rows
    assert plan!='warm'and 0<replay<=B
    old=training(ds,seed,'warm',N)
    r=roll(ds,seed,'replay');r.shuffle(old)
    ans=[]
    for j in range(steps):
        ans.extend(rows[j*B:(j+1)*B]+old[j*replay:(j+1)*replay])
    return ans
def probes(ds,seed,c,limit=1024):
    d=data(ds,seed,c,'test')
    r=roll(ds,seed,c,'test')
    r.shuffle(d)
    rows=[]
    for x in d[:limit]:
        w=worlds(x,r)
        for k in VIEWS:
            role='review' if k=='review' else 'live'
            p=prompt(x,role,w[k]);y=act(x,role,w[k])
            assert (y!=default(x))==(k=='change')
            rows.append((p,y,x[0],role,k))
    return rows

def indicators(logits,gold):
    pred=logits.argmax(-1)
    assert pred.shape==gold.shape and gold.ndim==2 and gold.shape[1]==len(VIEWS)
    d,l,h,o,a=(pred==gold).T
    assert np.all(gold[:,0:1]==gold[:,[1,3,4]]) and np.all(gold[:,0]!=gold[:,2])
    assert np.isfinite(logits).all()
    return dict(ordinary=d,listed=l,edited=h,irrelevant=o,review=a,F=l&h,R=l&o&a,
           F_blank=d&h,triple=d&l&h,all5=d&l&h&o&a,noop=pred[:,2]==pred[:,1],
           stale=pred[:,2]==gold[:,0],review_override=pred[:,4]==gold[:,2],
           other_change=pred[:,3]!=pred[:,0])
def metrics(logits,gold):return {k:round(float(np.mean(v)),7) for k,v in indicators(logits,gold).items()}

def verify(ds,seed):
    m=policy(ds,seed)
    assert len({t for g in m for t in g['labels']})==sum(len(g['labels'])for g in m)
    sets={f'{k}_{s}':set(x[0]for x in data(ds,seed,k,s))for k in COHORTS for s in ['train','test']}
    assert sum(map(len,sets.values()))==len(set.union(*sets.values()))
    rows={p:stream(ds,seed,p,0,steps=8)for p in PLANS}
    for a,b,c,u in zip(rows['empty'],rows['other'],rows['mixed'],rows['confirm']):
        assert a[1:4]==b[1:4]==u[1:4]
        assert b[2:4]==c[2:4]
        assert (a[1]!=c[1])==(c[4]=='change')
    assert sum(i[4]=='change'for i in rows['warm'])==24
    for side in COHORTS:
        t=probes(ds,seed,side)
        q=np.array([j[1]for j in t]).reshape(-1,5)
        assert len(t)==5120
        assert len({row[0]for row in t})==len(t)
        assert metrics(np.eye(3)[q],q)['all5']==1 and metrics(np.eye(3)[np.broadcast_to(q[:,:1],q.shape)],q)['F']==0
    print(ds,seed,fp(m),{k:len(v)for k,v in sets.items()},flush=True)

if __name__=='__main__':
    for d in DSETS:
        for s in SEEDS:verify(d,s)
    print('ALL DELTA CHECKS OK')


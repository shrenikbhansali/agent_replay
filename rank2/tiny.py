"""Short witnesses fixing each prompt's comparison reports and several rounded means."""
from rank2.short_table import Q,weights
from pathlib import Path
from math import comb
import json,sys,os

def rotate(row,c):return row[c:]+row[:c]
def complement(row):return ''.join('10'[int(v)] for v in row)
def twins(rows,c):
    return rows+[complement(rotate(r,c)) for r in rows], [rotate(r,c) for r in rows]+[complement(r) for r in rows]

def words(counts,r,c):
    n=len(counts)
    assert n%2==c%2==0 and 0<c<n and all(isinstance(v,int) and 0<=v<=r for v in counts)
    assert sum(counts[:c])==r*c//2 and sum(counts[c:])==r*(n-c)//2
    # Consecutive copies go to the next row cyclically. At most r per column.
    rows=[['0']*n for _ in range(r)]
    pos=0
    for j,v in enumerate(counts):
        for _ in range(v):
            rows[pos][j]='1'
            pos=(pos+1)%r
    return [''.join(x) for x in rows]

def rank_table(rows):
    t=len(rows[0])
    p=list(map(sum,zip(*(list(map(int,r)) for r in rows))))
    return [Q(sum(comb(t-i-1,k-1)*v for i,v in enumerate(p)),len(rows)*comb(t,k)) for k in range(1,t+1)]

def verify(rows,c,stop):
    a,b=twins(rows,c)
    t=len(a[0])
    assert 1<stop<t and t%2==c%2==0
    for i,(v,w) in enumerate(zip(a,b)):
        assert len(v)==len(w)==t and set(v)=={'0','1'} and v[0]=='1' and w[0]=='0'
        h=c if i<len(rows) else t-c
        assert w==rotate(v,h)
        assert 2*v.count('1')==t and 2*v[:h].count('1')==h
        # Every matching observes a constant shift of zero on this row.
    x=rank_table(a);y=rank_table(b)
    assert all(u+v==1 for u,v in zip(x,y)) and x[-1]==1 and y[-1]==0
    assert all(round(10000*u)==5000 for u in x[:stop]+y[:stop])
    assert max(abs(u-v) for u,v in zip(x[:stop],y[:stop]))<Q(1,10000)
    assert x[0]==y[0] and x[1]==y[1]
    return dict(rows=rows,c=c,stop=stop,t=t,prompts=len(a),curve=list(map(str,x)),gap=[float(u-v) for u,v in zip(x,y)])

def solve(t,c,stop,r,secs):
    import numpy as np
    from scipy.optimize import Bounds,milp,LinearConstraint
    W=np.array([weights(t,i) for i in range(3,stop+1)],float)
    A=(W-np.roll(W,c,axis=1))*1e4
    C=np.zeros((2,t));C[0,:c]=1;C[1,c:]=1
    h=1 if r==0 else r
    lo=np.zeros(t);lo[0]=h;hi=np.full(t,h);hi[c]=0
    # Scale the discrepancy by 10000, then constrain it strictly inside the bin.
    H=np.vstack([C,A])
    q=np.array([c,t-c])*h/2
    # LP screening for continuous feasibility. Integer program uses no extra nuisance variables.
    E=np.full(stop-2,.99999*h)
    opt={'time_limit':secs,'mip_rel_gap':1.}
    z=milp(np.zeros(t),integrality=int(r>0),bounds=Bounds(lo,hi),
           constraints=LinearConstraint(H,np.r_[q,-E],np.r_[q,E]),options=opt)
    if z.x is None:return dict(status=z.status)
    if not r:return dict(status=z.status,continuous=True)
    v=words(np.rint(z.x).astype(int).tolist(),r,c)
    return dict(status=z.status,witness=verify(v,c,stop))

def run(t,stop,secs,limit):
    out=Path(os.environ['RANK_PRIVATE'])/f'tiny_{t}_{stop}.json'
    record=dict(t=t,stop=stop,seconds=secs,job=os.environ['SLURM_JOB_ID'],attempts=[])
    todo=list(range(2,t//2+1,2))
    for r in [0,1,2,4,8,16,32,64,128,256]:
        if r>=limit or not todo:break
        for c in todo.copy():
            res=solve(t,c,stop,r,secs)
            print(t,stop,r,c,res['status'],'witness' in res,flush=True)
            record['attempts'].append(dict(r=r,c=c,**res))
            if not r and res['status']==2:todo.remove(c)
            if 'witness' in res:
                if c==2:limit=0
                else:limit=r
                break
        out.write_text(json.dumps(record,indent=2)+'\n')
        if limit==0:break

def check(path):
    z=json.loads(Path(path).read_text())
    for q in z['attempts']:
        if 'witness' in q:
            w=q['witness']
            assert w==verify(w['rows'],q['c'],z['stop'])
            print(path,w['prompts'],w['c'],w['stop'],max(map(abs,w['gap'][:w['stop']])))
    return z
if __name__=='__main__':
    if sys.argv[1].endswith('.json'):
        for p in sys.argv[1:]:check(p)
    else:run(*map(int,sys.argv[1:]))

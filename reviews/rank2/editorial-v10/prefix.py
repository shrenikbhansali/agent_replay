"""Replay existing upper certificates under partial pass-count disclosures.

Only sufficient results for partial disclosures. No optimization or estimation.
Counts include the short table and assume exact proportions and pass rate.
"""
from pathlib import Path
from itertools import accumulate
import sys,json,gzip
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'practical-v9'))
from histogram_check import Panel,records,MATERIAL,PROOFS

def exposure(h,r):
    # h[0],...,h[r-1] known. In counts, a is the remaining mass,
    # b is the number of passes remaining after r per tail row.
    n=sum(h)
    t=len(h)-1
    mean=sum(i*m for i,m in enumerate(h))
    a=n-sum(h[:r])
    b=mean-sum(i*h[i] for i in range(r))-r*a
    assert 0<=b<=a*(t-r)
    c=[n-sum(h[:i]) for i in range(1,r+1)]
    c.extend(min(a,max(0,b-i*a)) for i in range(t-r))
    assert len(c)==t and sum(c)==mean and c==sorted(c,reverse=True)
    # Check directly using a coarse distribution with the same mass and
    # mean in the unreported tail and all its mass at neighboring integers.
    g=h[:r]+[0]*(t-r+1)
    if a:
        u,v=divmod(b,a)
        g[r+u]=a-v
        if v:g[r+u+1]=v
    assert sum(g)==n and all(sum(g[i+1:])==w for i,w in enumerate(c))
    assert all(x>=y for x,y in zip(accumulate(c),accumulate(sum(h[i+1:]) for i in range(t))))
    return c

def run():
    assert __debug__
    archive=json.loads(gzip.decompress(MATERIAL.read_bytes()))
    extra=json.loads(gzip.decompress(PROOFS.read_bytes()))
    certified=[set() for _ in range(6)]
    strong=[set() for _ in range(6)]
    observed=set()
    allkeys=set()
    for tag,_,data in records():
        p=Panel(data,archive[tag]['powers'])
        h=data['class_counts']
        limits=[exposure(h,r) for r in [0,1,2,3,4,p.t]]
        assert limits[-1]==p.c
        for k in range(2,p.t+1):
            if k in p.grid:continue
            key=(tag,k)
            allkeys.add(key)
            order=sorted(range(p.j),key=lambda j:-p.u[j][k])
            j,second=order[:2]
            if p.u[j][k]-p.u[second][k]>p.b: observed.add(key)
            def upper(i,d):
                coeff=[p.initial(i,k,d)]
                saved=extra[tag].get(f'{i},{k},{d}')
                if saved:coeff.append(saved[0])
                bounds=[]
                for c in limits:
                    p.c=c
                    v=min(p.outside(i,k,d,a) for a in coeff)
                    assert v>=d*p.u[i][k]
                    bounds.append(v)
                assert bounds==sorted(bounds,reverse=True)
                return bounds
            minus=upper(j,-1)
            rivals=[upper(i,1) for i in order[1:]]
            for z,cost in enumerate(minus):
                floor=-cost-max(w[z] for w in rivals)
                if floor>0:certified[z].add(key)
                if floor>p.b:strong[z].add(key)
    assert len(allkeys)==515 and len(observed)==58
    assert [len(a) for a in certified]==[251,297,310,316,324,377]
    assert [len(a&observed) for a in certified]==[38,53,55,57,58,58]
    assert [len(a) for a in strong]==[2,7,8,8,8,15]
    assert all(x<=y for group in [certified,strong] for x,y in zip(group,group[1:]))
    assert all(x<=y&observed for x,y in zip(strong,certified))
    assert len(set(t for t,k in certified[-1]-certified[0]))==12
    assert observed-certified[0]=={(t,k) for t in ['h6','h7'] for k in range(20,30)}
    assert observed-certified[3]=={('h7',24)}
    print('| Panel | Omitted | Measured > band | Table | + zero | + zero to three | + full | Full guarantee > band |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for tag in list(archive)+['Total']:
        cases={q for q in allkeys if tag=='Total' or q[0]==tag}
        print('|',tag,'|',' | '.join(str(len(cases&group)) for group in
              [allkeys,observed,certified[0],certified[1],certified[4],certified[5],strong[-1]]),'|')
    return allkeys,certified,strong,observed

if __name__=='__main__':run()

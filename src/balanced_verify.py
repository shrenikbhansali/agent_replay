"""Small stand-alone reader for both certificates, using exact rationals."""
import csv,sys
from fractions import Fraction as F
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/threeway'
n=50000;N=25000
mix=(30,24,34,12)

def check(tag='proof'):
    D,P={'proof':(35,57),'independent':(36,64)}[tag]
    scores=[[0,0] for i in range(n+1)]
    miss=0
    for i,w in enumerate(mix):
        with (OUT/f'{tag}_{i}.csv').open() as f:
            count=0
            for j,r in enumerate(csv.DictReader(f),1):
                assert int(r['component'])==i and int(r['m'])==j
                count+=1
                miss=max(miss,int(r['omitted']))
                for a,key in enumerate(('Q','H')):
                    u=int(r[key]);assert u>=0
                    scores[j][a]+=w*u
            assert count==n
    rows=[]
    assert scores[n][0]==scores[1][1]==0
    for m,(q,h) in enumerate(scores[1:],1):
        u=F(q,100<<D)
        r=u*F(n*N+2*m,(n-m)*N) if m<n else F(0,1)
        v=F(h,100<<D)
        rows.append(dict(m=m,q=u,h=v,total=r,maximum=max(r,v)))
    with (OUT/f'{tag}_bound.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('largest unassigned outer mass',tag,miss,F(miss,1<<P),float(F(miss,1<<P)))
    for k in ('total','h','maximum'):
        x,m=max((r[k],r['m'])for r in rows)
        print(tag,k,m,x,float(x))
    assert x<F(587,200)
    return rows

if __name__=='__main__':
    c=check()
    if sys.argv[1:]!=['first']:
        v=check('independent')
        print('maximum total bound ratio difference',float(max(abs(a['total']-b['total'])for a,b in zip(c,v))))


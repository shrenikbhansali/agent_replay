"""Recombine rational nonhit inequalities for all nontrivial classes, n=50,000."""
from marks_certificate import quota_q
from fractions import Fraction as F
from pathlib import Path
import csv,sys
import stats_io as io

n,N=50000,25000
PATH=io.RES/'assist/cert'

def reference(m):
    l=n-m
    assert 1<=m<=n-2
    q=quota_q(m)*m/l
    return (l-(1+F(l,N))*q)/(l-1)

def pathwise(m):
    # q>=0, R-q<=n. Unqueried rows <=2m after additional current requests.
    l=n-m
    if l<=2*m:return F(n**3)
    return F(n**3,l*(l-1)*(l-2*m))

def collect(name):
    rows={}
    for f in PATH.glob(f'{name}_*.csv'):
        if not f.stem.split('_')[-1].isdigit():continue
        with f.open()as z:
            for data in csv.DictReader(z):
                m,u,t,D,o,den=map(int,[data[k]for k in ['m','upper','fee','D','omitted','F']])
                assert 1<=m<n-1 and u>=t>=0 and m not in rows
                assert 0<=o<den and t*den*m*(n-m)>=o*D*N*n*n
                pq=F(u,D)
                a=reference(m)
                b=pathwise(m)
                assert a>0
                ratio=min(pq,b)/a
                rows[m]=dict(m=m,upper=pq,path=b,lower=a,ratio=ratio,decimal=float(ratio),fee=float(F(t,D)))
    assert sorted(rows)==list(range(1,n-1)),(len(rows),name)
    io.write(f'assist/cert/{name}_combined.csv',[rows[k]for k in sorted(rows)])
    for lo,hi in [(1,400),(401,2000),(2001,20000),(20001,49000),(49001,49998),(1,49998)]:
        r=max((rows[i]for i in range(lo,hi+1)),key=lambda x:x['ratio'])
        print(name,lo,hi,r['m'],r['ratio'],float(r['ratio']),r['decimal']**.5,'fee',r['fee'])
    print('maximum fee',max(r['fee']for r in rows.values()))
    return rows

if __name__=='__main__':
    for name in sys.argv[1:]:collect(name)

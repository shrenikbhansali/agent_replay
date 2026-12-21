"""Check agreement of two independent exact calculations on every count.
P compares two different (one-sided) upper bounds. Only Q has two sides.
"""
from pathlib import Path
import csv
from fractions import Fraction as F
import stats_io as io
BASE=io.RES/'assist'

def gather(folder,b):
    a={}
    for p in (BASE/folder).glob(f'b{b}_*.csv'):
        with p.open()as f:
            for v in csv.DictReader(f):
                n,m,P,Q,omitted,fee,D,R,down,L,toll=map(int,v.values())
                assert n==b and 1<=m<=b and m not in a
                assert 0<=down<=Q and fee*R>=omitted*16*b*D
                a[m]=(P,Q+fee,down,L,toll,D,omitted,R)
    assert sorted(a)==list(range(1,b+1))
    return a

def overlap(b):
    a=gather('inner119',b)
    c=gather('innerpy',b)
    largest=F(0);wide=F(0);narrow=F(10);zero=0
    for m in a:
        l,u,v,e,t,d,o,f=a[m]
        w,x,y,j,k,h,r,g=c[m]
        assert v*h<=x*d and y*d<=u*h,(b,m)
        # Nonhit bounds for the identical (pre-extension) quantity.
        # Both have outward rounding and a toll. Do not require equality.
        width=F(min(u*h,x*d)-max(v*h,y*d),2*d*h)
        assert width>=0
        wide=max(wide,width);narrow=min(narrow,width)
        zero+=width==0
        largest=max(largest,F(abs(e*h-j*d),2*d*h))
    return dict(b=b,counts=len(a),narrow=str(narrow),broad=str(wide),width=float(wide),zero=zero,
                nonhit_delta=float(largest))
def main():
    rows=[overlap(b) for b in (48848,48849,48850)]
    assert sum(r['counts']for r in rows)==146547
    io.write('assist/overlap.csv',rows)
    for folder in ('inner119','innerpy'):
        z=io.csv_rows(BASE/folder/'fit.csv')
        assert len(z)==7 and max(float(v['mse'])for v in z)<1.086
        print(folder,z[-1])
    print(rows)
if __name__=='__main__':main()

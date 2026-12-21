"""Lift the two integer certificates in 105 to every real mark vector.

Called with 'first' or 'both'. Does not need scores, NumPy, or float
arithmetic for any of its checks. See notes 104 and 106.
"""
import csv,sys
from fractions import Fraction as F
from pathlib import Path
from envelope import n,N,A,M,limits,scales
from pilot_certificate import ratios

HERE=Path(__file__).resolve().parents[1]
BASE=HERE/'results/pilot'
ONE=BASE/'proof/certificate.csv'
TWO=BASE/'second.csv'
OUT=BASE/'signed'


def quota_q(m):
    """Conservative quota Q divided by m^2/N."""
    if m<=M:
        e=F(m,N)
        ratio=A*(1+e/(1-e)**3)/(1-A/N)
    else:
        ratio=A*N*(1+F(1,m))/(N-1-A)
    return ratio*F(n-m,n)


def certificate(path):
    data=[]
    with path.open() as f:
        reader=csv.DictReader(f)
        for m,r in enumerate(reader,1):
            assert int(r['m'])==m
            row=tuple(map(int,list(r.values())[:9]))
            _,t,P,Q,gap,fee,top,d,scale=row
            assert d>0 and gap>=0 and 0<=t<=m and fee*scale>=gap*16*N*d
            # The conditional Q on retained mass is exact up to one
            # upward step, the final weighted sum costs at most one more.
            lo=F(max(0,Q-2),d)
            if 'Q_low' in r:
                alt=F(int(r['Q_low']),d)
                assert abs(lo-alt)<=F(2,d)
                lo=max(lo,alt)
            hi=F(Q+fee,d)
            assert 0<=lo<=hi
            pv=F(P+fee,d)
            info=ratios(row)
            target=quota_q(m)
            h=s=F(0)
            if m>1:
                assert target<m
                s=(m*pv-lo)/(m-1)
                h=(m*pv-lo)/(m-target)
            assert h>=0 and s>=0
            if m==n:assert Q==0
            data.append(dict(m=m,**info,scale_contrast=s,quota_contrast=h,
                     quota=max(h,info['quota_Q']),scale=max(s,info['scale_Q']),
                     qlo=lo,qhi=hi,P=pv,quota_qhi=target))
    assert len(data)==n
    return data


def csvfile(name,rows):
    path=OUT/(name+'.csv')
    if path.exists():
        with path.open() as f:
            assert list(csv.DictReader(f))==[{k:str(x) for k,x in r.items()} for r in rows]
    else:
        with path.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)


def study(which):
    assert which in ('first','both')
    OUT.mkdir(exist_ok=True,parents=True)
    prev=None;ret=[]
    for tag,file in [('first',ONE),('second',TWO)]:
        values=certificate(file)
        if prev:
            # Q is exact on retained support in both proofs. Both
            # resulting closed intervals must intersect on every m.
            for a,b in zip(prev,values):
                assert a['m']==b['m']
                assert max(a['qlo'],b['qlo'])<=min(a['qhi'],b['qhi']),(a,b)
            print(n,'overlapping Q certificates')
        for k in ['K','quota_P','quota_Q','quota_contrast','scale_P','scale_Q','scale_contrast','quota','scale']:
            v,m=max((p[k],p['m']) for p in values)
            print(tag,k,v,m,float(v))
            ret.append(dict(label=tag,measure=k,bound=v,m=m,decimal=float(v)))
        csvfile(tag,values)
        csvfile(tag+'_summary',ret[-9:])
        prev=values
        if which=='first':break
    print('within 5%',all(t['bound']<=F(21,20)for t in ret))


if __name__=='__main__':study(sys.argv[1])

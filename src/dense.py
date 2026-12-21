"""Study 111. Check the approximate crossover on fixed tables after validation."""
from fractions import Fraction as R
from math import sqrt
import sys
from collections import defaultdict
import stats_io as io

n=50000;W=2;N=25000;J=5624;s=n-W*J;x0=J/s

def predict(m,t):
    x=m/n;v=t/m
    slope=x0/x;contrast=N/J-1/(W*x)
    cut=1/(1+W*x0*(1-x))
    coeff=(1-x)*v/(1-x*v)
    return cut,slope,contrast,coeff,sqrt(slope*coeff+contrast*(1-coeff))


def check(stage):
    rows=io.csv_rows(io.RES/f'point/{stage}_law.csv')
    data=[];signs=defaultdict(list)
    for r in rows:
        if r['method']!='mixed':continue
        t=int(r['t']);m=int(r['m'])
        if m*100<17*n or not r['ratio']:continue
        assert m>0 and 0<t<=m and t<n
        cut,ms,ct,alpha,pred=predict(m,t)
        obs=sqrt(float(r['ratio']))
        assert abs(pred-1)<1e-9 or (pred<1)==(t/m>cut)
        signs[int(r['source'])].append(obs)
        q=R(m*(n-m)*(n-s),s*(n-1))
        h=(q+m*m)*R(m-J,J*(m-1))
        v=R(t,m)
        finite=float(q*v**2+h*v*(1-v))
        rel=finite/(float(r['pp'])*500)**2
        data.append({**{k:r[k]for k in ('study','dataset','source','side','unit','m','t')},
                    'x':m/n,'v':t/m,'x0':x0,'v0':cut,'total':ms,'composition':ct,
                    'alpha':alpha,'pred':pred,'observed':obs,'error':abs(pred-obs),
                    'cap_finite':rel,'wrong':int((pred<1)!=(obs<1)),
                    'miss':int((pred<1)!=(obs<1) and abs(pred-1)>.005)})
    assert data
    io.write(f'audit/dense_{stage}.csv',data)
    print(stage,len(data),'x0',x0,'predicted improvements',sum(r['pred']<1 for r in data),
         'observed improvements',sum(r['observed']<1 for r in data),
         'worst error',max(r['error'] for r in data),
         'wrong',sum(r['wrong']for r in data),'big misses',sum(r['miss']for r in data))
    print('max difference from cap MSE',max(abs(r['cap_finite']-1) for r in data))
    print('reversals',[(k,v) for k,v in signs.items() if min(v)<1<max(v)])
    print('largest abs error',max(data,key=lambda r:r['error']))

if __name__=='__main__':check(sys.argv[1])


"""Apply study 114 to the 60 prior/fresh tables retrospectively.
Uses pairwise aggregates, with no model inference and no new folds.
"""
import csv,sys,math
from functools import lru_cache
from collections import defaultdict
import numpy as np
from fifty_risk import hyper
from point_law import raw,quota
import stats_io as io
import balanced_three as b
from short_three import small
import plug

n=b.N
assert n==50000

@lru_cache(maxsize=256)
def moments(m):
    iv=np.zeros(7)
    for comp,rate in enumerate((.30,.24,.34,.12)):
        L,_,_=b.TABLE[comp];R=n-L
        cs,p=hyper(n,m,R)
        for count,prob in zip(cs,p*rate):
            c=int(count)
            if prob<1e-22:continue
            J=b.reserve(comp,c);s=n-2*J
            if c<=32:
                Q,H,bias,verified,cost=small(m,L,c,J)
                z,w=hyper(L,m-c,2*J)
                C=m-z
                f=w@(np.maximum(0,2*(J-C))//3)
                assert abs(s+2*(w@np.minimum(C,J))+3*f-cost)<1.e-7
                iv+=prob*np.array([1,Q,H,bias,verified,cost,s+f])
                if m<=0:assert Q==0
            elif s==R:
                j=min(c,J);q=n*c/s
                iv+=prob*np.array([1,(q-m)**2,q*q*(m-j)/(j*(m-1)),q-m,j,s+2*j,s])
            else:
                z,w=hyper(L,m-c,2*J)
                C=m-z;j=np.minimum(J,C)
                q=n*C.astype(float)/s
                H=q*q*(m-j)/(j*(m-1))
                iv+=prob*np.array([1,w@((q-m)**2),w@H,w@(q-m),w@j,s+2*(w@j),s])
    assert abs(iv[0]-1)<1.e-11
    vals=dict(zip('mass Q H bias profiles cost screen'.split(),iv/iv[0]))
    vals['mass']=iv[0]
    assert vals['cost']<=n+1.e-6
    return dict(**vals,m=m,cross=0,D2=0)

def small_checks():
    cert=io.csv_rows(io.RES/'threeway/proof_bound.csv')
    assert len(cert)==n
    for m in [0,*range(1,115),250,771,1400,5308,9012,11004,25600,49998,49999,50000]:
        r=moments(m)
        if not m:continue
        sc=(n//2)/m**2
        for k in ['Q','H']:
            val=r[k]*sc
            assert val<=float(math_fraction(cert[m-1][k.lower()]))+1.e-8,(m,k,val)
        if m in (1,4,6,50000):print('checked',m,r,flush=True)

def math_fraction(s):
    from fractions import Fraction
    return Fraction(s)

def apply():
    dense=io.csv_rows(io.RES/'threeway/dense_panels.csv')
    lookup={(p['study'],p['source'],p['side']):p for p in dense}
    rows=[];groups=defaultdict(list)
    for stage in ['prior','fresh']:
        info=io.csv_rows(io.RES/f'point/{stage}_law.csv')
        for p in info:
            if p['method']!='quota':continue
            i=p['study'];ds=p['dataset'];m=int(p['m']);t=int(p['t'])
            if i=='107':group='xnli_'+ds
            elif i=='97':group='massive_'+ds
            elif i=='89':group='topic'
            else:group='reviews'
            r=moments(m);loss=raw(r,t)/n**2
            match=lookup[i,p['source'],p['side']]
            assert abs(float(p['mse'])-float(match['quota']))<1e-12
            den=float(p['mse'])
            row={**{k:p[k]for k in ('study','dataset','unit','source','side','t')},**r,
                'quota':den,'mse':loss,'rmse_pp':100*math.sqrt(loss),
                'ratio':math.sqrt(loss/den) if den else '', 'dense':float(match['mse'])}
            rows.append(row)
            for a in [stage,group]:groups[a].append(row)
    assert len(rows)==120
    io.write('threeway/balanced_panels.csv',rows)
    out=[]
    for g,rs in groups.items():
        def pool(key):return max(100*np.sqrt(np.mean([r[key]for r in rs if r['side']==side])) for side in ['1','2'])
        est=pool('mse');ref=pool('quota');control=pool('dense')
        m=max(r['ratio']for r in rs if r['ratio']!='')
        summary=dict(group=g,panels=len(rs)//2,quota=ref,dense=control,balanced=est,
            ratio=est/ref,worst=m,bias=max(abs(r['bias'])for r in rs),
            cost=np.mean([r['cost'] for r in rs]))
        out.append(summary)
        print('group',g,round(est,5),round(est/ref,6),round(m,6),flush=True)
    io.write('threeway/balanced_summary.csv',out)

if __name__=='__main__':
    small_checks()
    apply()


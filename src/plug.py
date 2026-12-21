"""Retrospective dense three-batch comparator. Note 114.
Only small examples and previously measured tables. No replacement of the
prespecified testing protocol as these are hindsight analyses.
"""
import sys,math
from functools import lru_cache
from collections import defaultdict
import numpy as np
import stats_io as io
from point_law import n,quota,raw
from fifty_risk import hyper

R=n//3

def allocation(c):
    if not 0<=c<=R:raise ValueError(c)
    s=R+(n-R-2*c)*R//(R+2*c)
    return s,(n-s)//2

@lru_cache(maxsize=256)
def moments(m):
    v=np.zeros(7,dtype=np.longdouble)
    cs,pc=hyper(n,m,R)
    for c,prob in zip(cs,pc):
        if prob<1.e-24:continue
        s,J=allocation(int(c))
        z,w=hyper(n-R,m-c,n-s)
        C=m-z
        j=np.minimum(C,J)
        q=np.where(j>0,n*C.astype(float)/s,0.)
        f=prob*w
        assert 0<=s<=n and np.min(j)>=0 and np.max(s+2*j)<=n
        H=q*q*(m-j)/(np.maximum(1,j)*max(1,m-1))
        for k,x in enumerate((1.,q-m,(q-m)**2,H,s+2*j,j,s)):
            v[k]+=np.sum(f*x)
    assert abs(v[0]-1)<1.e-11
    d=dict(zip('mass bias Q H cost profiles screen'.split(),(v/v[0]).astype(float)))
    d['mass']=float(v[0])
    d.update(m=m,cross=0,D2=0)
    return d

def small():
    rows=[]
    for m in range(1,51):
        r=moments(m);v=quota(m)
        one=math.sqrt(raw(r,1)/raw(v,1))
        total=math.sqrt(r['Q']/v['Q'])
        comp=math.sqrt(r['H']/v['H']) if m>=2 else 0.
        rows.append(dict(**r,single=one,total=total,contrast=comp))
    io.write('threeway/dense_small.csv',rows)
    print('small m=1',rows[0],flush=True)
    print('worst constant among small',max(rows,key=lambda r:r['total']))

def panels():
    details=[];group=defaultdict(list)
    for stage in ('prior','fresh'):
        rec=io.csv_rows(io.RES/f'point/{stage}_law.csv')
        for v in rec:
            if v['method']!='quota':continue
            m=int(v['m']);t=int(v['t'])
            r=moments(m)
            q=float(v['mse']);risk=raw(r,t)/n**2
            ds=v['dataset']
            if stage=='fresh':ds='xnli_'+ds
            elif v['study']=='97':ds='massive_'+ds
            elif ds.startswith('amazon'):ds='reviews'
            else:ds='topic'
            detail={**{k:v[k] for k in ('study','dataset','unit','source','side','t')},**r,
                    'mse':risk,'quota':q,'rmse_pp':100*math.sqrt(risk),
                    'ratio':math.sqrt(risk/q) if q else ''}
            details.append(detail)
            group[ds].append(detail);group[stage].append(detail)
    assert len(details)==120
    io.write('threeway/dense_panels.csv',details)
    rows=[]
    for key,v in group.items():
        def maximum(column):
            return max(100*np.sqrt(np.mean([a[column]for a in v if int(a['side'])==s])) for s in [1,2])
        own=maximum('mse');ref=maximum('quota')
        row=dict(group=key,panels=len(v)//2,max_pp=own,quota=ref,ratio=own/ref,
                 worst=max(z['ratio'] for z in v if z['ratio']!=''),
                 bias=max(abs(z['bias']) for z in v),cost=np.mean([z['cost']for z in v]))
        rows.append(row)
        print('dense',row,flush=True)
    io.write('threeway/dense_summary.csv',rows)


if __name__=='__main__':
    (io.RES/'threeway').mkdir(exist_ok=True)
    small()
    panels()


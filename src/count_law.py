"""Retrospective fixed-table risks of study 116. No model calls.
Use normalized probability recursions. The integer calculations are separate.
"""
import math,sys
from functools import lru_cache
from collections import defaultdict
from pathlib import Path
import numpy as np
from count_audit import N as n,capacity,PLANS
from count_verify import OUT,read
from point_law import raw,quota
from fifty_risk import hyper
import stats_io as io


@lru_cache(maxsize=256)
def bound(tol):
    return read('proof',OUT if tol==1 else OUT/'five')

@lru_cache(maxsize=1024)
def moments(m,tol):
    r,_,_,cut,stop=PLANS[tol]
    v=np.zeros(10,dtype=np.longdouble)
    for c,gamma in zip(*hyper(n,m,r)):
        c=int(c)
        if gamma<1e-26:continue
        J=capacity(tol,c)
        a=2*J
        z,w=hyper(n-r,m-c,a)
        C=m-z
        j=np.minimum(C,J)
        full=c>cut
        f=(a-2*j)//(3 if full else 1) if c<=stop else np.zeros_like(j)
        t=n-a+f
        b=z*f.astype(float)/a
        var=b*(a-f)*(a-z)/(a*(a-1))
        scale=np.where(j>0,n/t,0)
        q=scale*(C+b)
        qvar=scale**2*var
        e=j+b if full else j
        if full:
            # Conditional on a shortage f is zero, else verification is complete.
            h=np.where(C>J,q*q*(m-j)/np.maximum(j,1),scale**2*((C+b)*(z-b)-var))
        else:
            h=(qvar+q*q)*(m-j)/np.maximum(j,1)
        cost=t+2*(j+f*int(full))
        assert cost.max()<=n
        for k,item in enumerate([1.,q-m,(q-m)**2+qvar,h/max(1,m-1),cost,t,e,f,C>J,np.where(C>J,C-J,0)]):
            v[k]+=gamma*np.sum(w*item)
    err=abs(v[0]-1)
    assert err<1e-11,(m,tol,err)
    d=dict(zip('mass bias Q H cost screen verified extra shortage missing'.split(),(v/v[0]).astype(float)))
    d.update(m=m,cross=0,D2=0)
    if m:
        a,b,_=bound(tol)[m]
        for key,up in [('Q',a),('H',b)]:
            gap=up/2**35-d[key]*(n//2)/(m*m)
            assert gap>=-2e-9,(m,tol,key,gap)
    return d


def check():
    rows=[]
    for tol in PLANS:
        for m in [*range(21),50,120,154,159,176,230,265,275,276,277,300,325,400,500,568,710,820,908,
                  960,1030,1210,1270,1320,1333,1334,1335,1400,1550,1930,2600,3410,4590,5230,7600,10500,
                  14500,20576,27112,33445,40940,45100,48571,49998,49999,50000]:
            z=moments(m,tol)
            q=quota(m)
            t=np.arange(m+1)
            v=t.astype(float)/max(m,1)
            risk=v*v*z['Q']+v*(1-v)*z['H']
            ref=v*v*q['Q']+v*(1-v)*q['H']
            ratio=risk/np.maximum(ref,tol**2)
            peak=int(np.argmax(ratio))
            rows.append(dict(plan=tol,**z,ratio=ratio[peak],t=peak,risk=risk[peak],quota=ref[peak]))
        print('max in grid',max((r['ratio'],r['m'],r['t'])for r in rows if r['plan']==tol))
    io.write('absolute/actual.csv',rows)


def measured():
    cases=[]
    for v in io.csv_rows(io.RES/'threeway/dense_panels.csv'):
        tag=v['dataset']
        key={'97':'massive_','107':'xnli_'}.get(v['study'])
        tag=key+tag if key else 'reviews'if tag.startswith('amazon')else 'topic'
        cases.append(dict(study=v['study'],dataset=v['dataset'],group=tag,unit=v['unit'],source=v['source'],
                          side=int(v['side']),m=int(v['m']),t=int(v['t']),quota=float(v['quota'])*n*n))
    assert len(cases)==120
    for v in io.csv_rows(io.RES/'euro/risks.csv'):
        if v['method']=='quota'and v['metric']in ('t1','t2'):
            cases.append(dict(study='115',dataset=v['task'],group='euro_'+v['task'],unit=v['sid'],source=v['model'],
                              side=int(v['metric'][1]),m=int(v['m']),t=int(v['value']),quota=float(v['quota'])))
    assert len(cases)==168
    allrows=[];summary=[]
    for tol in PLANS:
        bygroup=defaultdict(list)
        for a in cases:
            m,t,q=a['m'],a['t'],a['quota']
            assert abs(raw(quota(m),t)-q)<=max(5e-9,5e-8*q),(a,m,t,q)
            d=moments(m,tol)
            mse=raw(d,t)
            adj=mse/max(q,tol**2)
            assert adj<(1.13524 if tol==1 else 1.04715)
            z=dict(**a,plan=tol,mse=mse,bias=d['bias']*t/max(m,1),cost=d['cost'],verified=d['verified'],
                   rmse=math.sqrt(mse),ratio=math.sqrt(mse/q)if q else '',adjusted=math.sqrt(adj))
            allrows.append(z)
            for k in [a['group'],'all','euro'if a['study']=='115'else 'before']:
                bygroup[k].append(z)
        for key,vals in bygroup.items():
            def pool(k):
                return max(np.sqrt(np.mean([v[k]for v in vals if v['side']==j]))for j in [1,2])
            ref=pool('quota')
            cur=pool('mse')
            summary.append(dict(plan=tol,group=key,n=len(vals)//2,quota=ref,root=cur,ratio=cur/ref if ref else '',
                            worst_abs=max(v['rmse']for v in vals),excess=max(v['rmse']-math.sqrt(v['quota'])for v in vals),
                            worst=max([v['ratio'] for v in vals if v['ratio']!=''],default=''),
                            adjusted=max(v['adjusted']for v in vals),cost=np.mean([v['cost']for v in vals])))
            print(tol,key,len(vals)//2,round(cur,6),round(cur/ref,6)if ref else None,round(summary[-1]['adjusted'],5))
    io.write('absolute/panels.csv',allrows);io.write('absolute/summary.csv',summary)


if __name__=='__main__':
    if sys.argv[1]=='check':check()
    elif sys.argv[1]=='panels':measured()
    else:raise ValueError(sys.argv)

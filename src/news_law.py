"""Census risks for the prospective comparisons in note 117."""
import math
import sys
from collections import defaultdict
from functools import lru_cache
from fractions import Fraction
import numpy as np
import stats_io as io
from news import *
import point_law as pl
import point_report as pr
import plug
import balanced_risk as br
from fifty_risk import hyper

AUX=('regularized','cautious','sparse')
OTHERS=('uniform','groups','previous','mixed','mixed_base')
ALL=RULES+AUX+OTHERS+('five',)

import euro_law as previous
import count_law

def law(m,proof):
    result=previous.law(m,proof)
    result['stopped']=dict(result['stopped'],cost=N)
    result['one']=count_law.moments(m,1)
    result['five']=count_law.moments(m,5)
    return result

def table(sid,b):
    board=load(RESULT)
    assert board['commit']==digest(COMMIT)and load(COMMIT)['launch']==digest(LAUNCH)
    return restore(BASE/'tables.npz',board['views'])[f'{sid}_{b}']

def measure(sid):
    rec=[];memo=[];proof=pr.proofs()
    fixed=io.csv_rows(REPORT/'cases.csv')
    for band in range(4):
        head=ident(sid,band)
        xy=table(sid,band)
        y=xy[0];m=int(y.sum())
        x1,x2=xy[1:]
        t=[int(np.sum(y&~x))for x in (x1,x2)]
        match=[r for r in fixed if int(r['sid'])==sid and int(r['band'])==band]
        assert len(match)==2 and [int(r['t'])for r in match]==t
        assert all(int(r['m'])==m for r in match)
        both=int(np.sum(y&~x1&~x2))
        extra=previous.duplicates(data(sid,band),xy)
        assert extra["groups"]==N and extra["disagreement"]==0
        memo.append(dict(**head,m=m,t1=t[0],t2=t[1],both=both,**extra))
        key=law(m,proof)
        ref=key['quota']
        for metric,v,v2 in [('t1',t[0],None),('t2',t[1],None),('diff',t[0]-t[1],sum(t)-2*both),('total',m,None)]:
            refvar=pl.raw(ref,v,v2)
            for k in ALL:
                a=key[k]
                # As in 107, use imputation on the primary binary queries only.
                # In a difference both corrections cancel. The hit count is q.
                moment=key['mixed_base'] if k=='mixed' and metric in ('diff','total') else a
                risk=pl.raw(moment,v,v2)
                if refvar==0 and k!='mixed':assert risk<1e-10,(m,v,v2,k,risk)
                if k=='stopped':assert risk<=refvar*1.048046+1e-7
                if k=='balanced':assert risk<=refvar*2.935+1e-7
                if metric in ('t1','t2')and k=='one':assert risk<1.135232*max(1,refvar)
                if metric in ('t1','t2')and k=='five':assert risk<1.047146*max(25,refvar)
                rec.append(dict(**head,m=m,t1=t[0],t2=t[1],both=both,metric=metric,value=v,method=k,
                           mse=risk,quota=refvar,rmse=math.sqrt(risk),pp=math.sqrt(risk)/500,
                           ratio=math.sqrt(risk/refvar) if refvar else '',
                           bias=a['bias']*v/max(m,1),Q=a['Q'],H=a['H'],cost=a['cost'],adjusted=math.sqrt(risk/max(refvar,1)),
                           verified=a.get('profiles',a.get('verified',''))))
        print(head,'current mistakes',m,'regressions',t,'complete memo cost',extra['cost_if_complete'],flush=True)
    assert len(rec)==4*4*len(ALL)
    io.write(f'news/risks_{sid}.csv',rec);io.write(f'news/duplicates_{sid}.csv',memo)


def collect():
    panel=[r for s in range(6)for r in io.csv_rows(REPORT/f'risks_{s}.csv')]
    memo=[r for s in range(6)for r in io.csv_rows(REPORT/f'duplicates_{s}.csv')]
    assert len(panel)==24*4*len(ALL) and len(memo)==24
    io.write('news/risks.csv',panel);io.write('news/duplicates.csv',memo)
    rows=[];store={}
    for task in (*TASKS,'all'):
        n=6 if task!='all' else 24
        js=[x for x in panel if x['task']==task or task=='all']
        def pool(sub,key='mse'):
            means=[]
            for metric in ('t1','t2','diff','total'):
                a=[float(v[key]) for v in sub if v['metric']==metric]
                assert len(a)==n
                means.append(np.sqrt(np.mean(a)))
            return np.array(means)
        denom=pool([r for r in js if r['method']=='quota'])
        print('panel',task,'denominator',denom)
        reference=max(denom[:2])
        for k in ALL:
            sub=[x for x in js if x['method']==k]
            vals=pool(sub)
            use=max(vals[:2])
            ratio=use/reference if reference else ''
            case=dict(task=task,method=k,n=n,side1=vals[0],side2=vals[1],diff=vals[2],total=vals[3],worst=use,
                      quota=reference,ratio=ratio,pp=use/500,excess=use-reference,
                      diff_ratio=vals[2]/denom[2] if denom[2] else '',total_ratio=vals[3]/denom[3] if denom[3] else '',
                      cost=np.mean([float(v['cost'])for v in sub]),
                      worst_adjusted=max(float(v['adjusted'])for v in sub if v['metric']in ('t1','t2')),
                      pooled_one=use/max(1,reference))
            rows.append(case);store[(task,k)]=case
            if k in RULES+AUX:print(k,round(use,6),round(ratio,5) if reference else None)
    io.write('news/summary.csv',rows)
    short=store[(TASKS[0],'dense')]['ratio']
    full=store[(TASKS[-1],'dense')]['ratio']
    print('primary',short,full,'full >=3, >=2x short, short <=1.2',bool(short and full and full>=3 and full>=2*short and short<=1.20))
    near=sum(1<=int(r['m'])<=20 and int(r['t1'])+int(r['t2'])>0 for r in memo if r['task']=='full')
    counts=[sum(int(v['m'])for v in memo if v['task']==k)for k in TASKS]
    print('secondary twentyfold',counts[0]>0 and counts[0]>=20*counts[-1],counts,'nonzero rare full',near)
    other=store[('full','balanced')]['ratio']
    stop=[store[(task,'stopped')]['ratio']for task in TASKS]
    print('balanced >1.25 full',bool(other and other>1.25),other,'stopped within 1.024',all(not r or r<1.024 for r in stop),stop)
    for label in ('cases','arms'):
        allrows=io.csv_rows(REPORT/f'{label}.csv')
        if label=='cases':
            for k in ('marginal','joint','total'):
                print(k,sum(int(r[k])for r in allrows),'of',len(allrows))
            continue
        for k in RULES:
            q=[r for r in allrows if r['method']==k]
            assert len(q)==24 and all(int(v['cost'])<=N for v in q)
            err=np.array([[float(r[v])for v in ['err1','err2']]for r in q])
            print('one draw',k,'cost',sum(int(r['cost'])for r in q),'MAE',np.abs(err).mean(),'RMSE',np.sqrt((err**2).mean()))
            if k=='dense':
                visible=sum(abs(float(r[f'err{s}']))>=.5 for r in q if r['task']=='full'for s in (1,2))
                print('visible in full',visible,'predicted at least one',visible>=1)

if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:measure(int(sys.argv[1]))

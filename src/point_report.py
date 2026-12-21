"""Compare seven rules on the 54 prior tables and six fresh ones in 107."""
import sys,csv,time,itertools
import math
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict
import numpy as np
import stats_io as io
import point_law as law
import panel_risk as risk
import xn

N=50000
ROOT=io.ROOT
DST=io.RES/'point'
BLOCKS=6


def data(stage):
    if stage=='prior':
        values=[]
        for size in (7,13):
            for i,x in enumerate(io.csv_rows(io.RES/f'cohort/cases_{size}.csv')):
                values.append(('69',f'amazon{size}',str(i),x))
        for note,folder in (('89','release'),('97','multilingual')):
            for x in io.csv_rows(io.RES/f'{folder}/cases.csv'):
                key=f"{x['model']}_{x['seed']}_{x['update']}"
                values.append((note,x['dataset'],key,x))
        assert len(values)==54 and len({v[:3] for v in values})==54
        return values
    if stage=='fresh':
        check=xn.load(xn.FINISHED)
        assert check['commit']==xn.digest(xn.COMMIT) and check['changed']==0
        p=xn.REPORT/'cases.csv'
        assert check['files']['cases']==xn.digest(p)
        rows=io.csv_rows(p)
        assert len(rows)==6
        return [('107',x['task'],x['size'],x) for x in rows]
    raise ValueError(stage)


def proofs():
    p=io.RES/'pilot/signed/first.csv'
    with p.open() as f:
        return [None]+[tuple(float(F(r[k])) for k in ('qlo','qhi','P')) for r in csv.DictReader(f)]


def verify(m,values,proof):
    c={r['method']:r for r in values}
    if m:
        sc=(N/2)/(m*m)
        v=c['stopped']
        x,y,z=proof[m]
        q=v['Q']*sc;p=v['P']*sc
        assert x-1.e-8<=q<=y+1.e-8 and (m==1 or p<=z+1.e-8),(m,x,y,q,z,p)
        assert v['Q']<=1.05*c['quota']['Q']+1.e-8
        assert v['H']<=1.05*c['quota']['H']+1.e-8
        mix=c['mixed']
        co=mix['Q']-mix['H']
        targets=[0,m]
        if co<0:
            peak=-(mix['H']+2*mix['cross'])/(2*co)
            targets.append(max(0,min(m,int(round(peak*m)))))
        assert max(law.raw(mix,t) for t in targets)*sc<=.989380
    return c


def cuts():
    proof=proofs()
    for m in (0,1,2,3,5,17,46,176,363,673,1789,4096,9021,16017,22000,39002,48871,49999,50000):
        t0=time.monotonic()
        label=verify(m,law.all_rules(m),proof)
        for v in label.values():
            assert abs(v['mass']-1)<1.e-10
        print('passed',m,round(time.monotonic()-t0,2),[round(v['Q'],5) for v in label.values()])
    print('OK')


def block(stage,b):
    rows=[];t0=time.monotonic();proof=proofs()
    for i,(note,dataset,key,row) in enumerate(data(stage)):
        if i%BLOCKS!=b:continue
        n,m,table,ts,us,g=risk.from_record(row)
        assert n==N
        law0=risk.quotas(n,m,g,2)
        compare=verify(m,law.all_rules(m),proof)
        main=compare['quota']
        for j,t in enumerate(ts):assert np.isclose(law.raw(main,t)/N**2,law0['mse'][j,j],rtol=1.e-8,atol=1.e-17)
        assert abs(law0['cost']-main['cost'])<1.e-5
        for name,rec in compare.items():
            for side,t in enumerate(ts,1):
                count=law.raw(rec,t);ref=law.raw(main,t)
                ratio=count/ref if ref>1.e-13 else ''
                prior=compare['mixed_base'] if name=='mixed' else rec
                difference=law.raw(prior,ts[0]-ts[1],ts[0]+ts[1]-2*g[0,1])
                rows.append(dict(study=note,dataset=dataset,unit=key,source=i,**rec,
                    side=side,t=t,prevalence=t/max(m,1),mse=count/N**2,pp=100*math.sqrt(count)/N,
                    ratio=ratio,norm=count*N/(2*max(m,1)**2),diff_mse=difference/N**2))
        print('done',i,m,round(time.monotonic()-t0,2),flush=True)
    DST.mkdir(exist_ok=True,parents=True)
    io.write(f'point/{stage}_{b}.csv',rows)


def collect(stage):
    rows=[]
    for i in range(BLOCKS):rows+=io.csv_rows(DST/f'{stage}_{i}.csv')
    assert len(rows)==len(data(stage))*7*2
    rows.sort(key=lambda r:(int(r['source']),r['method'],int(r['side'])))
    pool=defaultdict(list)
    for r in rows:
        for group in set(['all','study'+r['study'],r['dataset']]):
            pool[group,r['method']].append(r)
    summary=[]
    for (group,method),v in sorted(pool.items()):
        sides=[[x for x in v if int(x['side'])==side] for side in [1,2]]
        mean=lambda z,col:sum(float(x[col]) for x in z)/len(z)
        pp=[100*math.sqrt(mean(z,'mse')) for z in sides]
        ratios=[float(r['ratio']) for r in v if r['ratio']!='']
        worst=max(v,key=lambda z:float(z['norm']))
        summary.append(dict(group=group,method=method,tables=len(sides[0]),side1=pp[0],side2=pp[1],
                      max_pp=max(pp),rms=100*math.sqrt(mean(v,'mse')),max_rel=math.sqrt(max(ratios)) if ratios else '',
                      max_norm=worst['norm'],worst=worst['source'],side=worst['side'],
                      contrast=100*math.sqrt(mean(v,'diff_mse')),cost=mean(v,'cost'),screen=mean(v,'screen'),
                      verified=mean(v,'verified')))
    ref={v['group']:v['max_pp'] for v in summary if v['method']=='quota'}
    for v in summary:
        v['rmse_ratio']=v['max_pp']/ref[v['group']]
        if v['method'] in ('quota','mixed','stopped','groups','previous'):
            print(v['group'],v['method'],round(v['max_pp'],6),round(v['rmse_ratio'],5))
    io.write(f'point/{stage}_law.csv',rows)
    io.write(f'point/{stage}_summary.csv',summary)


if __name__=='__main__':
    if sys.argv[1]=='check':cuts()
    elif sys.argv[1]=='collect':collect(sys.argv[2])
    else:block(sys.argv[1],int(sys.argv[2]))

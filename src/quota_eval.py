"""Exact terminal risk by summing the known cost composition of the Y-first quota."""
import sent_risk as study
import quota as q
import numpy as np
import stats_io as io
from datetime import datetime, timezone
import sys


def cases(name):
    if name in ('new','transfer','increment'):return study.cases(name)
    if name=='wmt25':
        rows=io.csv_rows(io.RES/'transfer/combined_w.csv')
        return [dict(r,dataset=r['case']) for r in rows if r['method']=='srs' and r['percent']=='2' and r['task']=='regression']
    raise ValueError(name)


def run(name):
    rows=cases(name)
    res=[]
    for r in rows:
        n=int(r['n']);a,t,u,d=(int(r['n'+x]) for x in ['00','01','10','11'])
        assert n==a+t+u+d
        for swap in ([0,1] if name=='new' else [0]):
            T,U=(u,t) if swap else (t,u)
            m=T+d
            for pc in study.GRID:
                B=int(n*pc//100)
                budget=n+B
                s=min(n,max(budget//2,budget-m))
                limit=study.srs(n,T,s)/n**2
                for method in ['pathak','kremers','uncorrected']:
                    actual=q.law(n,m,T,budget,method)
                    if method=='pathak':
                        assert actual['mse']<=limit+1.e-13
                        assert abs(actual['calls']-min(n+m,budget))<1.e-7
                    res.append(dict(study=name,family=r['family'],dataset=r['dataset'],swap=swap,
                                    percent=pc,n=n,t=T,m=m,old=U+d,B=B,method=method,bound=limit,
                                    s_star=s,pair=study.srs(n,T,budget//2)/n**2,**actual))
    assert len(res)==len(rows)*9*(2 if name=='new' else 1) and len(rows)>0
    io.write(f'sentiment/quota_{name}.csv',res)
    for method in ['pathak','kremers','uncorrected']:
        r=[a for a in res if not a['percent'] and not a['swap'] and a['method']==method]
        print(method,len(r),'pool RMS',100*np.sqrt(np.mean([a['mse'] for a in r])),
              'vs SRS',100*np.sqrt(np.mean([a['pair'] for a in r])),
              'max bias',max(abs(a['bias']) for a in r))


if __name__=='__main__':
    for name in sys.argv[1:]:run(name)

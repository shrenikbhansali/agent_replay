"""Retrospective local variational constants on all paired grade cells."""
from stats_io import *
import argparse
import missed
import menu
import local_game as lg
import fraction_cone as fc
import time


def cohorts(case):
    A,f,*_=missed.instance(case.q)
    w=[];types=[];ms=[];laws=[]
    for n,r,p in zip(case.count,f,case.law):
        if n==0:continue
        kind,m,keep,_=lg.reachable(menu.Kind(A,r),A@p)
        w.append(n/case.n)
        types.append(kind)
        ms.append(m)
        laws.append(p[keep])
    assert np.isclose(sum(w),1.)
    return types,w,ms,laws


def one(case,alpha):
    types,w,ms,laws=cohorts(case)
    value=fc.evaluate(types,w,ms,alpha,laws)
    raw=max(1e-14,value['C_sq'])
    return dict(**case.key,q=case.q,n=case.n,alpha=alpha,**value,
                ratio=value['Q_sq']/raw,ratio_min=value['Q_sq']/max(1e-14,value['C_upper']),
                G_rmse=np.sqrt(value['G_sq']/case.n))


def get(k,m,seed):
    if k=='qa':
        from qa_grade import CACHE,ordinal_stream
        with np.load(CACHE) as z:yield from ordinal_stream(dict(z),'native',0)
    else:yield from missed.stream(k,m,[seed])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('model')
    p.add_argument('seed',type=int)
    a=p.parse_args()
    dest='_'.join([a.name,a.model,str(a.seed)])
    (RES/'fractions').mkdir(exist_ok=True)
    rows=[]
    t=time.monotonic()
    for case in get(a.name,a.model,a.seed):
        for alpha in [.02,.05,.1,.25]:
            print(round(time.monotonic()-t,2),case.key['split'],case.key['change'],case.q,alpha,end=' ')
            r=one(case,alpha)
            rows.append(r)
            print('ratio',round(r['ratio'],6),'min',round(r['ratio_min'],6),'G',round(r['G_rmse'],6))
    write('fractions/'+dest+'.csv',rows)
    print('done',dest,len(rows))


if __name__=='__main__':main()

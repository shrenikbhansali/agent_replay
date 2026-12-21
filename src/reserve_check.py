"""Finite design risks as the population grows. No learned models used."""
import math,itertools
import numpy as np
import reserve,cohort_law as coh
import sent_risk as sr
import dense
import stats_io as io


def highest(m,A,B):
    u=1. if 2*A>=B else B/(2*(B-A))
    x=np.array([int(u*m),min(m,int(u*m)+1)])
    v=x/max(1,m)
    risk=A*v*v+B*v*(1-v)
    j=risk.argmax()
    return int(x[j]),risk[j]


def evaluate(n,k,m):
    entry=reserve.coefficients(n,k,m)
    a,b=entry['A'],entry['B']
    s,c,p,extra=coh.states(n,m,n,k)
    A=p@((c/s-m/n)**2)
    B=p@(c*(m-c)/s**2)/max(1,m-1)
    y,x,u,limit=dense.saddle(k,m/n)
    yy,xx,uu,static_limit=dense.saddle(k,m/n,adaptive=False)
    screen,cap,_=dense.sizes(n,n,k,m/n,True)
    l,both,coef=dense.sizes(n,n,k,m/n,False)
    aa=float(dense.screen(n,m,m,screen,cap))
    t=m//2;v=t/m
    bb=(float(dense.screen(n,t,m,screen,cap))-v*v*aa)/(v*(1-v)) if m>1 else 0.
    assert bb>=-1.e-15
    T=np.arange(m+1)
    values=sr.nested(n,T,m,l,both,coef)/n**2
    u1,r1=highest(m,a,b)
    uq,rq=highest(m,A,B)
    u2,r2=highest(m,aa,bb)
    rate=k*(m/n)**2
    return dict(n=n,k=k,m=m,bound=m/n,limit=limit,u=u,design=screen,cap=cap,uhat=u2/m,two=n*r2,
        curve=n*r1,curve_u=u1/m,curve_a=n*a,curve_b=n*b,quota=n*rq,quota_u=uq/m,
        static_limit=static_limit,batch=n*float(values.max()),batch_u=float(values.argmax()/m),static_u=uu,
        scaled_curve=n*r1/rate,scaled_quota=n*rq/rate,scaled_limit=limit/rate,
        curve_ratio=n*r1/limit,quota_ratio=n*rq/limit,batch_ratio=n*float(values.max())/static_limit,
        two_ratio=n*r2/limit,checked=entry['checked'],accepted=entry['accepted'],unused=entry['unused'])


def main():
    rows=[];complete=[]
    for n in (96,512,4096,16384,65536):
        for k in [1,2,4,8,16]:
            grid=set([2,max(1,round(math.log(n))),round(n**.33),round(math.sqrt(n)),round(n**.75)])
            grid.update(max(1,round(n*w)) for w in [.001,.005,.01,.02,.04,.05,.1,.15,.2,.25,.3,.4,.5])
            for m in sorted(grid):
                if m>n//2:continue
                rows.append(evaluate(n,k,m))
            if n<=4096:
                best=0.
                for m in range(1,n//2+1):
                    data=reserve.coefficients(n,k,m)
                    t,v=highest(m,data['A'],data['B'])
                    best=max(best,v)
                    if m in grid:
                        complete.append(dict(n=n,k=k,m=m,exact=n*best,boundary=n*v,ratio=best/v))
            print(n,k,flush=True)
    io.write('cohort/reserve_grid.csv',rows)
    io.write('cohort/reserve_exact.csv',complete)
    print('maximum above boundary',max(r['ratio'] for r in complete))
    for r in rows:
        if r['n']==65536 and r['k'] in [1,2,8] and r['m'] in (11,256,6554,16384,32768):
            keys=['limit','curve_ratio','two_ratio','batch_ratio','quota_ratio','scaled_curve']
            print(r['k'],r['m'],[round(r[z],6) for z in keys])


if __name__=='__main__':main()

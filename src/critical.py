"""Critical extra allowance for three rounds. No real grades used.

Parameter b=1/W, c=e/log(N), y=reciprocal fraction left, r=1/((1+b)c).
The log distance log(y-exp(r)) is the unknown in the crossing equation.
Solve without subtracting two nearly equal constants; the printed cost
can agree with the singular boundary at displayed precision.
"""
import math
from pathlib import Path
import csv
import mpmath as mp
from scipy.optimize import minimize_scalar,brentq

out=Path(__file__).resolve().parents[1]/'results/slack'


def storefile(name,rows):
    out.mkdir(parents=True,exist_ok=True)
    if (out/(name+'.csv')).exists():
        with (out/(name+'.csv')).open() as f:
            assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in rows]
        return
    with (out/(name+'.csv')).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rate(y,t):
    """Full rate in t. Use the integral series very near t=0."""
    if y<=1 or t<0:raise ValueError
    if t*y<.001:
        return t*sum((-1)**(i+1)*((y*t)**i-t**i)/(i*(i+1)) for i in range(1,8))
    return (t+1/y)*math.log1p(t*(y-1)/(1+t))-(1-1/y)*math.log1p(t)


def rate_threshold(x,xi,level=1.):
    """Solve g>=xi with xi*I_(1/x)((g-xi)/xi) = level."""
    if not 0<x<1 or xi<0 or level<=0:raise ValueError
    if xi==0:return level/-math.log(x)
    def fun(t):return xi*rate(1/x,t)-level
    hi=max(1,level/xi)
    while fun(hi)<0:hi*=2
    return xi*(1+brentq(fun,0,hi,xtol=2.e-14))


def dual(y,r):
    # J_y(r) for finite y and r, for independent checks.
    if r>=math.log(y):return math.inf
    return -(1-1/y)*math.log1p(-math.expm1(r)/(y-1))-r/y


def terms(y,b,c,t):
    # Direct primal expression, including clipping.
    s=max(1-c*rate(y,t),0)
    d=max(0,t-(1+b)*max(c*rate(y,t)-1,0))
    v=min(1,(s+d)/(2*d)) if d else 1.
    return s*v+v*(1-v)*d,v,s,d


def crossing(b,c):
    """Find the unique nonconstant crossing, retaining log gaps."""
    with mp.workdps(64):
        b,c=mp.mpf(b),mp.mpf(c)
        a=1+b
        r=1/(a*c)
        y0=mp.exp(r)
        def eq(loggap):
            y=y0+mp.exp(loggap)
            J=(1-1/y)*(mp.log(y-1)-loggap)-r/y
            return (y-b)-(a+J/r)
        lo=-max(10,10*(y0+1)*(r+1))
        hi=max(4,r)
        assert eq(lo)<0<eq(hi)
        for _ in range(185):
            mid=(lo+hi)/2
            if eq(mid)<0:lo=mid
            else:hi=mid
        y=y0+mp.exp(mid)
        assert abs(eq(mid))<mp.mpf('1e-42')*(y+1)
        cost=max(1,(y-b)/4)
        assert cost>=max(1,(y0-b)/4)
        return dict(b=float(b),c=float(c),r=float(r),threshold=float(y0),
                    log_gap=float(mid),cross=float(y),y_feas=float(max(y,4+b)),
                    naive=float(max(1,(y0-b)/4)),K=float(cost),
                    difference=mp.nstr(cost-max(1,(y0-b)/4),18))


def critical(b):
    """Smallest c for which y=4+b attains risk 1."""
    with mp.workdps(72):
        b=mp.mpf(b)
        a=1+b;y=4+b
        lo=mp.mpf('0');hi=mp.log(y)
        for _ in range(210):
            r=(lo+hi)/2
            J=(1-1/y)*mp.log((y-1)/(y-mp.exp(r)))-r/y
            if a+J/r<4:lo=r
            else:hi=r
        base=1/(a*mp.log(y))
        end=1/(a*r)
        assert end>base and abs(a+J/r-4)<mp.mpf('1e-50')
        return dict(b=float(b),W=('limit' if not b else int(mp.nint(1/b))),
                   base=mp.nstr(base,25),threshold=mp.nstr(end,25),
                   relative=float(end/base-1),binding=float(y))


def check():
    # Compare direct primal optimization using the rate against the dual
    # at independent (y,c) pairs, including proximity to the threshold.
    rows=[]
    for b in [0,1/16,1/5,1/3,.5,1]:
        for y in [1.05,1.35,1.98,2,3.1,4,4.5,5,7,10,18,24]:
            for rr in [.1,.41,.57,.7,.8,.88,.94,.97,.99,.997,.999,.99999]:
                r=rr*math.log(y)
                c=1/((1+b)*r)
                J=dual(y,r)
                top=(1+b+J/r)/4
                predicted=max(1,top)
                # Directly solve the two pieces split at c I_y(t)=1.
                edge=rate_threshold(1/y,1,1/c)-1
                split=math.log1p(edge)
                end=math.log1p(1.e9+edge)
                ts=[0,edge]
                # On the second piece clipping at zero produces a flat
                # tail on which a unimodal optimizer can get stuck. Search
                # the strictly concave unclipped expression there, and
                # score all proposed locations with the actual objective.
                for l,h in [(0,split),(split,end)]:
                    def fun(z):
                        t=math.expm1(z)
                        return -terms(y,b,c,t)[0] if l==0 else ((1+b)*(c*rate(y,t)-1)-t)/4
                    res=minimize_scalar(fun,
                                       bounds=(l,h),method='bounded',options=dict(xatol=1.e-11))
                    ts.append(math.expm1(res.x))
                primal,t=max((terms(y,b,c,t)[0],t) for t in ts)
                v=terms(y,b,c,t)[1]
                # Check convexity of g_y(theta) in y through divided differences.
                yy=[y-0.02,y,y+0.02]
                gs=[rate_threshold(1/u,c) for u in yy]
                assert gs[0]-gs[1]>=gs[1]-gs[2]-1.e-10>=-1.e-10
                assert abs(predicted-primal)<2.e-7*predicted,(b,y,c,primal,predicted,t)
                rows.append(dict(b=b,y=y,c=c,theta=1/rate(y,t) if t>0 else '',v=v,
                                direct=primal,dual=predicted,error=abs(primal-predicted)))
    print('direct checks',len(rows),'max delta',max(v['error'] for v in rows))
    return rows


def run():
    bvals=[0,1/16,.1,.2,1/3,.5,1]
    thresholds=[critical(b) for b in bvals]
    for v in thresholds:print('threshold',v)
    storefile('critical_thresholds',thresholds)
    rows=check()
    storefile('critical_tests',rows)
    rows=[]
    for root in thresholds:
        b=root['b']
        for c in sorted([float(root['base']),float(root['threshold']),.2,.25,.3,.35,.4,.45,.5,.6,.7,.8,1.,2.,10.]):
            rows.append(crossing(b,c))
    print('extreme gap',max(rows,key=lambda v:float(v['difference'])))
    assert any(float(v['difference'])>0.001 for v in rows)
    assert all(v['K']==1 for v in rows if v['c']>=1)
    storefile('critical_curves',rows)

if __name__=='__main__':run()

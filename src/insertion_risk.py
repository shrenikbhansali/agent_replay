"""Risk from the hypergeometric distribution of all ordered binary grades.

For a fixed design and m this computes the entire quadratic in t numerically,
including a deliberately biased control. See note 90 for the formulas.
"""
import sys,math
from functools import lru_cache
import numpy as np
import stats_io as io
import insertion as ins
import switch_moments as sm
import fifty_risk as fr
import panel_risk as pr
from fifty_risk import hyper


N=50000
METHODS=('original','symmetric','insertion','plugin')


@lru_cache(maxsize=128)
def bands(design):
    limits={}
    for H in range(design.p+1):
        l=design.length(H)
        if l not in limits:limits[l]=[H,H]
        else:
            assert limits[l][1]==H-1
            limits[l][1]=H
    return limits


@lru_cache(maxsize=131072)
def joint(n,p,L,c,first,last):
    """Probability of the L band given c, and conditional moments of b."""
    if L==n-p:return (float(first<=c<=last),0.,0.)
    h,v=hyper(n-L,c,p)
    z=(first<=h)&(h<=last)
    a=v[z];b=c-h[z]
    mass=float(a.sum())
    if mass<1.e-26:return 0.,0.,0.
    mean=float((a@b)/mass)
    return mass,mean,float(a@((b-mean)**2)/mass)


def kernel(R,m,L,c,h,hm,b,var_b,a,j):
    """Elementwise P,Q conditioned on c,L,a, averaging over b and slots.

    For deliberately biased q, replace -m by -2 E q + m for P.
    E[q^2/j]-2 E q +m = E[(q-C)^2/C + m-C + q^2(C-j)/(Cj)].
    """
    s=L-h
    C=c+a
    w=R/(R-h);v=R/(R-hm)
    result={}
    result['original']=(*sm.kernel(m,L,h,c,a,j),np.zeros_like(a))
    def measure(x,var):
        D=np.maximum(C,1)
        P=(var+x**2)/D+(m-C)+(var+(C+x)**2)*(C-j)/(D*np.maximum(1,j))
        Q=var+(C+x-m)**2
        return P,Q,C+x-m
    result['symmetric']=measure(a*(h/s),0)
    coef=v-1+a*((w-v)/s)
    result['insertion']=measure(a*(w-1)+b*coef,var_b*coef**2)
    result['plugin']=measure((a+b)*(w-1),var_b*(w-1)**2)
    return result


@lru_cache(maxsize=256)
def law(d,m):
    """Combine masses. The conditional kernel integrates b analytically."""
    n=d.n;p=d.p;R=n-p
    totals={k:np.zeros(3) for k in METHODS}
    mass=cost=old=waves=partial=0.
    for L,(first,last) in bands(d).items():
        if first>m or last<m+p-n:continue
        for c,p0 in zip(*hyper(n,m,n-L)):
            if p0<1.e-24:continue
            c=int(c)
            p1,b,v=joint(n,p,L,c,first,last)
            prob=p0*p1
            if prob<1.e-24:continue
            h=int(d.reserve(L,c));hm=int(d.reserve(L,c-1)) if c>first and L<R else h
            assert d.W<=min(h,hm)<=max(h,hm)<L
            a,pmf=hyper(L,m-c,L-h)
            j=np.minimum(c+a,h//d.W)
            terms=kernel(R,m,L,c,h,hm,b,v,a,j)
            for method,data in terms.items():
                totals[method]+=prob*(np.array(data)@pmf)
            cost+=prob*(n-h+d.W*(pmf@j))
            old+=prob*(pmf@j)
            waves+=prob*((p>0)+(R>L)+1+pmf@(j>0))
            partial+=prob*(pmf@(j<c+a))
            mass+=prob
    assert abs(mass-1)<1.e-10 and cost<=n+1.e-6,(mass,cost)
    rows=[]
    for method,(P,Q,bias) in totals.items():
        P/=mass;Q/=mass;bias/=mass
        if method!='plugin':assert abs(bias)<5.e-9,(m,method,bias)
        if method=='symmetric':
            assert P<totals['original'][0]/mass+2.e-7 and Q<totals['original'][1]/mass+2.e-7
        worst_t,risk=sm.worst(m,P,Q)
        rows.append(dict(design=d.name,n=n,W=d.W,p=p,m=m,method=method,P=P,Q=Q,bias_m=bias,
                 worst_t=worst_t,worst=risk*n/(d.W*max(m,1)**2),
                 cost=cost/mass,verified=old/mass,waves=waves/mass,partial=partial/mass))
    return rows


def data(d,nn,m,ts):
    assert nn==d.n
    result=[]
    for v in law(d,m):
        for side,t in enumerate(ts,1):
            val=sm.evaluate(m,t,v['P'],v['Q'])
            assert val>=-1.e-9 and val*nn/(max(1,m)**2*d.W)<=v['worst']+1.e-9
            result.append(dict(**v,side=side,t=t,norm=val*nn/(max(1,m)**2*d.W),
                   bias=t/max(1,m)*v['bias_m']/nn,mse=max(0.,val)/nn**2,pp=100*math.sqrt(max(0.,val))/nn))
    return result


def cohort(d):
    rows=[];summary=[]
    for model in (7,13):
        inputs=io.csv_rows(io.RES/f'cohort/cases_{model}.csv')
        prior={r['method']:float(r['max_T']) for r in io.csv_rows(io.RES/f'cohort/summary_{model}.csv') if int(r['strict'])==0}
        for i,x in enumerate(inputs):
            n,m,_,ts,us,_=pr.from_record(x)
            rows+=[dict(size=model,panel=i,**v) for v in data(d,n,m,ts)]
        risks={}
        for method in METHODS:
            subset=[v for v in rows if v['method']==method and v['size']==model]
            # Mean is taken across the seven independent *panels*.
            vals=[]
            for side in (1,2):
                by=[z for z in subset if z['side']==side]
                total=sum(r['mse']-r['bias']**2 for r in by)+sum(r['bias'] for r in by)**2
                vals.append(100*math.sqrt(total)/len(inputs))
            maximum=max(vals);risks[method]=maximum
            item=dict(size=model,method=method,side1=vals[0],side2=vals[1],maximum=maximum,
                  quota=prior['quota'],ratio=maximum/prior['quota'],vs_base=maximum/risks['original'])
            print(item)
            summary.append(item)
    io.write(f'insertion/{d.name}_cohort.csv',rows)
    io.write(f'insertion/{d.name}_reviews.csv',summary)


def release(d):
    import release_report as rr
    rows=[]
    for row in rr.observed():
        n,m,_,ts,us,_=pr.from_record(row)
        rows+=[dict(**rr.meta(row),**v) for v in data(d,n,m,ts)]
    for z in rows:
        z['normalized']=z['norm']
        r=rr.observed()[int(z['sid'])*2+int(z['branch'])]
        z['norm_R']=z['norm']*(z['m']/max(int(r[k]) for k in ['m','m1','m2']))**2
    stats=rr.pool(rows)
    io.write(f'insertion/{d.name}_release.csv',rows)
    io.write(f'insertion/{d.name}_pooled.csv',stats)
    for r in stats:
        if r['group']=='all':print(r)


def grid(d):
    ms=sorted(set(range(51))|set(range(51,251,20))|set(range(300,2501,100))|
              set([700,777,1779,2222,3000,4750,6500,12000,17500,20000,25000,32500,40000,48000,50000]))
    rows=[r for m in ms for r in law(d,m)]
    for method in METHODS:
        group=[r for r in rows if r['method']==method]
        print('peak',max(group,key=lambda r:r['worst']))
        print('bias',max(abs(r['bias_m']) for r in group))
    io.write(f'insertion/{d.name}_grid.csv',rows)


if __name__=='__main__':
    globals()[sys.argv[1]](ins.original)

"""Fixed-population risk of the certified design, with two independent checks.

Conditional count summation integrates the finite hypergeometric laws. Mixes
over all schedules and gives expected budget, cost and waves. Scores reported
as proportions. The integer proof itself lives in panel_bound.cpp, verified
independently by panel_independent.py; no simulated quantity is a proof bound.
"""
import math,sys
from functools import lru_cache
import numpy as np
import stats_io as io
import panel_fifty as pf
import switch_moments as sm
import round_guarantees as rg
from batch_moments import hg
import dense

N=pf.N;W=2;P=pf.PILOT


@lru_cache(maxsize=512)
def hyper(t,m,k):
    """Stable ratio recursion. Keep generous support around the mode."""
    t,m,k=int(t),int(m),int(k)
    if not 0<=m<=t or not 0<=k<=t:raise ValueError((t,m,k))
    if t<1:return np.array([0]),np.array([1.])
    sd=math.sqrt(k*(t-k)*m*(t-m)/max(1,t*t*(t-1)))
    mode=((m+1)*(k+1))//(t+2)
    width=math.ceil(14*sd+50)
    lo=max(0,m+k-t);hi=min(k,m)
    v=np.arange(max(lo,mode-width),min(hi,mode+width)+1,dtype=np.int64)
    z=v[:-1].astype(float)
    q=(k-z)*(m-z)/((z+1)*(t-k-m+z+1))
    log=np.r_[0.,np.cumsum(np.log(q))]
    a=np.exp(log-log.max())
    p=a/a.sum()
    assert abs(p@v-k*m/t)<2.e-8
    if v[0]>lo:assert p[0]*t<1.e-18
    if v[-1]<hi:assert p[-1]*t<1.e-18
    return v,p


@lru_cache(maxsize=1)
def bands():
    out={}
    for H in range(P+1):
        length=pf.length(H)
        if length not in out:out[length]=[H,H]
        else:out[length][1]=H
    expected=io.csv_rows(io.RES/'rounds/cert1/bands.csv')
    assert out=={int(r['L']):[int(r['first']),int(r['last'])] for r in expected}
    return out


@lru_cache(maxsize=50000)
def probability(L,c):
    lo,hi=bands()[L]
    if lo==251:return float(c>=lo)
    H,p=hyper(N-L,c,P)
    return p[(lo<=H)&(H<=hi)].sum()


@lru_cache(maxsize=512)
def conditional(m):
    mass=0.
    sums=np.zeros(10)
    rare=0.
    for L,(first,last) in bands().items():
        if first>m or last<m+P-N:continue
        for c,p in zip(*hyper(N,m,N-L)):
            if p<1.e-24:continue
            w=p*probability(L,c)
            if w<1.e-24:continue
            h=pf.reserve(L,c)
            a,probs=hyper(L,m-c,L-h)
            tot=c+a;cap=h//W
            j=np.minimum(tot,cap)
            y=N-h;v=probs@j
            A,B=sm.kernel(m,L,h,c,a,j)
            waves=2+int(L<N-P)+probs@(j>0)
            mass+=w
            rare+=w*(L<N-P)
            sums+=w*np.array([probs@A,probs@B,y,v,y+W*v,waves,probs@(j<tot),L,h,probs@tot])
    assert abs(mass-1)<2.e-10,(mass,m)
    d=dict(zip(['u','v','y','verified','cost','waves','partial','L','h','C'],sums/mass))
    return dict(**d,sparse=rare/mass,mass=mass)


def risks(m,t):
    d=conditional(m)
    return [sm.evaluate(m,v,d['u'],d['v'])/N**2 for v in t]


def compare(n,m,W,reps,seed,guard=False):
    """Sample the randomized counts independently from both enumeration codes."""
    rng=np.random.default_rng(seed)
    if not guard and (n!=N or W!=2):raise ValueError
    p=n//2 if guard else P
    H=hg(rng,n,m,p,reps)
    if guard:L=rg.length(n,W,H)
    else:
        L=np.full(reps,n-p,dtype=np.int64)
        for length,(first,last) in bands().items():
            L[(H>=first)&(H<=last)]=length
    c=H+hg(rng,n-p,m-H,n-p-L)
    if guard:h=rg.reservation(W,L,c)
    else:
        b=np.minimum(2*c,P)
        dense=2*((25000*b+P+b-1)//(P+b))
        sparse=2*np.minimum(L//4,c+1+c*L//(n-L)+np.floor(np.sqrt(25000*c)*L/(N*8)).astype(int))
        h=np.where(H<=250,sparse,dense)
    a=hg(rng,L,m-c,L-h)
    j=np.minimum(a+c,h//W)
    u,v=sm.kernel(m,L,h,c,a,j)
    assert (n-h+j*W<=n).all()
    return u,v,(n-h+j*W)


def check(m,t,reps,seed):
    d=conditional(m)
    u,v,cost=compare(N,m,W,reps,seed)
    result=[]
    for i,g in enumerate(t,1):
        exact=sm.evaluate(m,g,d['u'],d['v'])
        simulated=sm.evaluate(m,g,u,v)
        po=float(np.mean(simulated))
        se=float(np.std(simulated,ddof=1)/math.sqrt(reps))
        z=(po-exact)/max(1.e-14,se)
        assert abs(po-exact)<=7*se+1.e-7,(m,t,z)
        result.append(dict(n=N,m=m,t=g,side=i,mse=exact/N**2,pp=100*math.sqrt(exact)/N,
               norm=exact*N/(2*max(m,1)**2),seed=str(seed),draws=reps,mc=po/N**2,mcse=se/N**2,
               discrepancy_z=z,mc_cost=cost.mean(),**d))
    return result


def cohort():
    import panel_risk as pr
    records=[];summary=[]
    for name in [7,13]:
        rows=io.csv_rows(io.RES/f'cohort/cases_{name}.csv')
        group=[]
        for index,r in enumerate(rows):
            n,m,_,ts,_,_=pr.from_record(r)
            assert n==N
            for item in check(m,ts,131072,[880411,name,index]):
                group.append(dict(size=name,panel=index,**item))
        prior={v['method']:float(v['max_T']) for v in io.csv_rows(io.RES/f'cohort/summary_{name}.csv') if int(v['strict'])==0}
        pp=[100*math.sqrt(sum(r['mse'] for r in group if r['side']==i))/len(rows) for i in [1,2]]
        out=dict(size=name,n=N,tables=len(rows),side1=pp[0],side2=pp[1],maximum=max(pp),
                quota=prior['quota'],relative=max(pp)/prior['quota'],uniform=prior['uniform'],
                avg_waves=np.mean([r['waves'] for r in group]),avg_cost=np.mean([r['cost'] for r in group]))
        print(out)
        summary.append(out)
        records+=group
    io.write('rounds/cert_cohort.csv',records);io.write('rounds/cert_comparison.csv',summary)


def proof_examples():
    guard_check=[]
    for w in [1,2,20]:
        rows=io.csv_rows(io.RES/f'rounds/synthetic_{w}.csv')
        for (nn,mm),q in io.group(rows,['n','m']).items():
            n,m=int(nn),int(mm)
            if n<16*w:
                k,j=rg.switch_finite.fixed(n,w)
                t=np.arange(m+1)
                v=np.array([dense.screen(n,i,m,k,j).item()*n**2 for i in t])
                i=int(v.argmax())
                val=float(v[i]);sd=0.;cost=None;reps=0
            else:
                reps=65536
                a,b,cost=compare(n,m,w,reps,[8722,n,w,m],True)
                i,val=sm.worst(m,a.mean(),b.mean())
                sd=float(sm.evaluate(m,i,a,b).std(ddof=1)/math.sqrt(reps))
                cost=cost.mean()
            q=n/(w*m*m)
            guard_check.append(dict(n=n,W=w,m=m,t=i,scaled=val*q,se=sd*q,reps=reps,cost=cost))
            assert val*q<16+7*sd*q
    io.write('rounds/guard.csv',guard_check)
    print('finite guard grid',max(guard_check,key=lambda r:r['scaled']))
    cert=io.csv_rows(io.RES/'rounds/cert1/certificate.csv')
    allrows=[]
    for m in [0,1,2,7,25,75,250,500,1000,1779,2000,2300,4000,8000,16000,30000,47500,50000]:
        d=conditional(m)
        if not m:
            assert d['u']==d['v']==0;continue
        maxrow=cert[m-1]
        assert m==int(maxrow['m'])
        for k,param in zip(('u','v'),('P','Q')):
            # The omitted probability bound applies to MSE, not necessarily
            # each separately maximized coefficient.
            assert d[k]*N/(2*m**2)<=float(maxrow[param])/(2**24)+.0001
        ts=[0,m//2,m]
        for r in check(m,ts,131072,[880301,m]):
            assert r['norm']<=float(maxrow['upper'])/(2**24)+1.e-11
            allrows.append(r)
    io.write('rounds/cert_examples.csv',allrows)
    print('example maximum',max(allrows,key=lambda r:r['norm']))


if __name__=='__main__':
    {'cohort':cohort,'examples':proof_examples}[sys.argv[1]]()

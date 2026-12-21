"""Finite count law for a rare-event paired audit and independent checks.

Computation uses case counts only. See notes 60 and 61. This is not a
finite-sample minimax solver. The plateau of this estimator is an upper
bound, and the corresponding lower bound on every policy is asymptotic.
"""
from fractions import Fraction
from math import comb, sqrt, ceil
from pathlib import Path

import numpy as np
from scipy.special import bdtrc

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'results'/'plateau'


def request(log,budget,rng):
    """Given codes 0=X0,1=X1,2=Y0,3=Y1 return positions sampled without replacement."""
    rows=np.flatnonzero(np.asarray(log)==3)
    if budget<1:raise ValueError('A positive review budget is needed')
    return rng.choice(rows,size=min(budget,len(rows)),replace=False)


def estimate(log,observed):
    """observed gives one X grade (1=error) on each requested position."""
    counts=np.count_nonzero(np.asarray(log)==3)
    if len(observed)>counts or (counts and not len(observed)):
        raise ValueError('Incompatible number of reviews')
    return 2*counts/len(log)*(1-np.mean(observed)) if len(observed) else 0.


def weight(m,B,exact=False):
    """E squared count error = T + weight(m,B) T (m-T). m errors including T regressions."""
    m,B=int(m),int(B)
    if B<1 or m<0:raise ValueError
    if m<=B:return Fraction(0) if exact else 0.
    if exact:
        return Fraction(4*sum(comb(m,i)*i*(i-B) for i in range(B+1,m+1)),
                        (1<<m)*m*(m-1)*B)
    if B==1:return 1.
    # Falling factorial binomial moments. bdtrc(k,n,p)=P(X>k) for X~Bin(n,p).
    return max(0.,(bdtrc(B-2,m-2,.5)-2*(B-1)/(m-1)*bdtrc(B-1,m-1,.5))/B)


def threshold(m):
    return 1 if m<=2 else (m+4)//3


def peak(m,B,exact=False):
    """Return one worst integer T and its mean squared count error."""
    w=weight(m,B,exact)
    if w*(m-1)<=1:t=m
    else:
        # If rounding erases an exponentially small difference, enforce the exact tie rule.
        t=min(m-1, (m+1/w+1)//2)
        t=int(t)
    if not exact and B<threshold(m):t=min(t,m-1)
    return t,t+w*t*(m-t)


def limit(k):
    if k<=0:raise ValueError
    return ((1-k)/(2-4*k),(1-k)**2/(4*k*(1-2*k))) if k<1/3 else (1.,1.)


def literal(m,T,B):
    """Independent enumeration over first logs and every possible reviewed composition."""
    mu=risk=Fraction(0)
    for i in range(T+1):
        for j in range(m-T+1):
            M=i+j
            d=min(B,M)
            q=Fraction(comb(T,i)*comb(m-T,j),(1<<m)*comb(M,d))
            for r in range(max(0,d-j),min(d,i)+1):
                p=q*comb(i,r)*comb(j,d-r)
                z=Fraction(2*M*r,d) if d else Fraction(0)
                mu+=p*z
                risk+=p*(z-T)**2
    return mu,risk


def verify():
    laws=cells=thresholds=0
    maxdiff=0
    for m in range(13):
        for T in range(m+1):
            for B in range(1,m+2):
                mu,observed=literal(m,T,B)
                assert mu==T and observed==T+weight(m,B,True)*T*(m-T)
                laws+=1
    for m in range(1,151):
        for B in range(1,m+2):
            w=weight(m,B,True)
            assert w>=weight(m-1,B,True)
            maxdiff=max(maxdiff,abs(float(w)-weight(m,B)))
            t,risk=peak(m,B,True)
            assert (risk==m)==(t==m)==(B>=threshold(m))
            assert risk*w.denominator==max(k*w.denominator+w.numerator*k*(m-k) for k in range(m+1))
            cells+=m+1;thresholds+=1
    assert maxdiff<1e-12
    print('exact two-stage laws',laws,'integer profiles',thresholds,
          'table/budget cells',cells,'max weight discrepancy',maxdiff)


def series():
    out=[]
    for m in [10,30,100,300,1000,3000,10000,30000,100000,300000,1000000]:
        for k in [.005,.01,.02,.05,.1,.2,.25,.3,1/3,.35,.4,.45,.5,2/3,1.,2.]:
            B=max(1,int(np.rint(k*m)))
            t,z=peak(m,B)
            opt,val=limit(B/m)
            out.append(dict(m=m,B=B,k=k,c=B/m,t=t,frac=t/m,peak=z/m,
                            u=opt,H=val,diff=z/m-val,B0=threshold(m),flat=B>=threshold(m)))
    return out


def chi_check():
    """Check the adjacent-count likelihood identity and inequality at finite M,J,B."""
    from scipy.stats import hypergeom
    out=[]
    for M in [31,300,5000,50000]:
        for J in sorted({1,2,ceil(M**.3),ceil(M**.65)}):
            for B in sorted({1,2,ceil(sqrt(M)),M//5,2*M//3}):
                if not 0<B<=M-J:continue
                h=np.arange(min(J,B)+1)
                q=hypergeom.pmf(h,M,J,B);p=hypergeom.pmf(h,M,J-1,B)
                L=(J-h)*(M-J+1)/(J*(M-J+1-B+h))
                assert max(abs(p-L*q))<2e-10 and abs(sum(q)-1)<2e-10
                chi=np.dot(q,(L-1)**2)
                upper=((M+1)**2*B*(J/M)*(1-J/M)*(M-B)/(M-1)+(J*B/M)**2)/(J*(M-J+1-B))**2
                assert 0<chi<upper*(1+1e-9)
                out.append(dict(M=M,J=J,B=B,chi=chi,upper=upper,asymptotic=B/(J*(M-B))))
    return out


def empirical():
    """One-direction rule on all transfer, WMT25 and incremental fits."""
    import pandas as pd
    results=ROOT/'results'
    out=[]
    for t in ['p','w','i']:
        inc=t=='i'
        df=pd.read_csv(results/('increment/combined.csv' if inc else 'transfer/combined_'+t+'.csv'))
        df=df[df.task=='regression'].copy()
        ids=['sid','branch','mode','percent'] if inc else ['case','percent']
        across=df.loc[df.method=='cross_rare',ids+['rmse']].rename(columns={'rmse':'across'})
        df=df[df.method=='sq_reg'].merge(across,on=ids,how='left',validate='1:1')
        assert np.array_equal(df.across.notna(),df.percent.isin([2,10]) if not inc else np.ones(len(df),bool))

        if inc:
            df['dataset']=df.old+'_'+df.branch+'_'+df['mode']
            df['case']=df.model+'_'+df.seed.astype(str)
        assert len(df)=={'p':24*4,'w':6*4,'i':32*3}[t],(t,len(df))
        for p in df.itertuples():
            n,T,B,m=p.n,p.n01,p.B,p.n01+p.n11
            t0,risk=peak(m,B)
            w=weight(m,B)
            out.append(dict(dataset=p.dataset,case=p.case,n=n,percent=p.percent,B=B,m=m,T=T,
                            xerr=(p.n10+p.n11)/n,yerr=m/n,eligible=t0>=max(0,p.n10+p.n11+m-n) and t0<=p.n00+p.n01,
                            count_threshold=threshold(m),possible01=t0,envelope=sqrt(risk)/n,
                            sq_reg=p.rmse,across=p.across,ht=sqrt(T+w*T*(m-T))/n,share_log=1/(1+w*(m-T)) if T else 0.))
    return pd.DataFrame(out)


def run():
    import pandas as pd
    DEST.mkdir(exist_ok=True,parents=True)
    verify()
    z=pd.DataFrame(series())
    z.to_csv(DEST/'exact.csv',index=False)
    print('asymptotic approximation')
    print(z[z.c>=.05].groupby('m')['diff'].agg(['min','max']).to_string())
    x=pd.DataFrame(chi_check())
    x.to_csv(DEST/'adjacent.csv',index=False)
    print('adjacent laws',len(x))
    d=empirical()
    d.to_csv(DEST/'cases.csv',index=False)
    g=d.groupby(['dataset','percent'])[['sq_reg','across','ht','envelope']].agg(lambda x:100*sqrt(np.mean(x*x)))
    print('empirical RMS percentage points')
    print(g.round(4).to_string())
    g.to_csv(DEST/'pooled.csv')


if __name__=='__main__':run()

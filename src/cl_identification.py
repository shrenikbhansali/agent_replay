"""Finite optimal replay designs under fixed bags. Columns are assignments, rows are errors."""
import itertools as it
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from math import factorial,comb
import numpy as np
from scipy.optimize import linprog
from cl_delta_report import save,DEST

def parts(k,cap=999):
    if not k:yield ()
    else:
        for n in range(min(cap,k),0,-1):
            for t in parts(k-n,n):yield (n,*t)

def bags(h):
    if not sum(h):yield ()
    else:
        for j,c in enumerate(h):
            if c>0:
                for u in bags(h[:j]+(c-1,)+h[j+1:]):yield (j,*u)

def rowsum(n,cap):
    if not cap:
        if n==0:yield ()
        return
    if n>sum(cap):return
    for v in range(min(n,cap[0])+1):
        for tail in rowsum(n-v,cap[1:]):yield (v,*tail)

def tables(rows,cols):
    if len(rows)==1:
        assert rows[0]==sum(cols)
        yield (cols,)
        return
    for vec in rowsum(rows[0],cols):
        for b in tables(rows[1:],tuple(w-v for w,v in zip(cols,vec))):yield (vec,*b)

def direct(h):
    a=np.array(list(bags(h)))
    b=np.repeat(np.arange(len(h)),h)
    assert len(a)==factorial(sum(h))//np.prod([factorial(x)for x in h])
    i,j=np.triu_indices(len(b),1)
    return np.concatenate((a!=b,a[:,i]!=a[:,j]),1).T.astype(int),a

def grouped(h):
    data=np.array(list(tables(h,h)))
    assert (data.sum(1)==h).all()and (data.sum(2)==h).all()
    constraints=[]
    for k,a in enumerate(h):
        z=data[:,k,:]
        constraints.append(1-z[:,k]/a)
        if a>1:constraints.append(1-(z*(z-1)).sum(1)/(a*(a-1)))
        for j,b in enumerate(h[:k]):
            constraints.append(1-(z*data[:,j,:]).sum(1)/(a*b))
    return np.stack(constraints),data

def maximum(m):
    r,c=m.shape
    # Minimize max separation after mixing comparisons, and verify a matching primal solution.
    d=linprog([0.]*r+[1.],A_ub=np.c_[m.T,-np.ones(c)],b_ub=np.zeros(c),
               A_eq=[([1.]*r+[0.])],b_eq=[1],bounds=[(0.,None)]*r+[(None,None)],method='highs')
    assert d.success,d.message
    v=d.fun;dual=d.x[:-1];w=-d.ineqlin.marginals
    assert abs(w.sum()-1)<1e-8 and w.min()>-1e-8 and abs(dual.sum()-1)<1e-8 and dual.min()>-1e-8
    assert abs(np.min(m@w)-v)<1e-8 and abs(np.max(dual@m)-v)<1e-8
    return v,w,dual

def analytic(m,r):
    # m repeated copies, r distinct singleton labels.
    if not r:return F(0),F(0)
    if r==1:return F(1,m),F(1)
    for t in range(min(m,r)):
        # neighbor interpolation of T(T−1) on [t,t+1] equals 2tT − t(t+1).
        u=F(m*(r*(r-1)+t*(t+1)),r*(r-1)+2*m*t)
        if t<=u<=t+1:return u/m,u
    raise ValueError((m,r))

def integer_check(h,expected):
    """Small cases. Certify exact upper AND lower bounds via two rational strategies."""
    a,values=direct(h)
    v,w,dual=maximum(a)
    def rational(z):
        out=[F(float(q)).limit_denominator(500000)for q in z]
        assert min(out)>=0 and sum(out)==1
        return out
    x,y=rational(w),rational(dual)
    lo=min(sum(t for t,b in zip(x,row)if b)for row in a)
    hi=max(sum(t for t,b in zip(y,col)if b)for col in a.T)
    assert lo==hi==expected
    base=np.repeat(range(len(h)),h).tolist()
    nofix=Counter(tuple(base[j]for j in p)for p in it.permutations(range(4))if all(j!=i for i,j in enumerate(p)))
    der=[F(nofix[tuple(z)],sum(nofix.values()))for z in values]
    value=min(sum(t for t,b in zip(der,row)if b)for row in a)
    return (value,dict(counts=''.join(map(str,h)),primal=' '.join(''.join(map(str,k))+'='+str(t)for k,t in zip(values,x)if t),
                dual=' '.join(str(j)+'='+str(t)for j,t in enumerate(y)if t),best=str(lo),deranged=str(value)))

def run():
    output=DEST/'design'
    forecast={(4,):(F(0),F(0)),(3,1):(F(1,3),F(1,3)),(2,2):(F(2,3),F(4,9)),
              (2,1,1):(F(2,3),F(5,9)),(1,1,1,1):(F(1),F(1))}
    rows=[];cert=[];nfull=0;number=0;ndirect=0;nformula=0
    for k in range(2,11):
        for h in parts(k):
            one=h[0]>1 and h[1:]==(1,)*(len(h)-1)
            if k>7 and len(h)>4 and not(one and k==8):continue
            # For 2,1,...,1 at k=8 the direct matrix alone is smaller than enumerating all tables.
            z=dict(k=k,h=' '.join(map(str,h)),words=0,tables=0,group_value='',full_value='',formula='',gamma='',delta='')
            check=[]
            if k<=7 or (k==8 and one):
                a,_=direct(h);q=maximum(a)[0]
                check.append(q)
                z.update(words=a.shape[1],full_value=q)
                number+=a.shape[1];nfull+=1
            if k<=7 or len(h)<=4:
                a,tab=grouped(h);p=maximum(a)[0]
                z.update(tables=len(tab),group_value=p)
                ndirect+=len(tab);check.append(p)
            if one:
                g,u=analytic(h[0],k-h[0])
                z['formula']=str(g);check.append(float(g));nformula+=1
            if h[0]==1:check.append(1.)
            err=max(check)-min(check)
            assert err<1e-8,(h,check)
            z.update(gamma=str(F(float(check[0])).limit_denominator(100000)),delta=err)
            rows.append(z)
            if k==4:
                best,der=forecast[h]
                actual,c=integer_check(h,best)
                assert actual==der,(h,der,actual)
                cert.append(c)
                print(c,flush=True)
        print('verified through',k,len(rows),nfull,number,ndirect,nformula,flush=True)
    save(output/'lp.csv',rows);save(output/'exact.csv',cert)
    print('certificates',len(cert),'max gap',max(x['delta']for x in rows))
if __name__=='__main__':run()

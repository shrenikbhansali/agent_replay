"""Exploratory finite balanced reserve for 114. No empirical panels, no fit of laws."""
import itertools
import math
from functools import lru_cache
import numpy as np
import scipy.optimize as so
from scipy.sparse import csr_matrix
import stats_io as io
from math import comb
from collections import defaultdict
n=50000;N=25000
C=13
M=32

@lru_cache(maxsize=1000000)
def cc(n,r):
    return comb(n,r) if 0<=r<=n else 0

def hyper(T,m,k,c):
    return cc(k,c)*cc(T-k,m-c)/cc(T,m)

def loss(L,c,h,partial=False):
    # h is the number of skipped current grades after the second wave.
    R=n-L
    assert isinstance(h,int) and h>0
    J=h//2
    out=np.zeros(M+1)
    for m in range(max(c,1),M+1):
        prob=hyper(n,m,R,c)
        if prob<1.e-15:continue
        y=0
        den=cc(L,m-c)
        for z in range(0,min(m-c,h)+1):
            pz=cc(h,z)*cc(L-h,m-c-z)/den
            if pz<1e-17:continue
            seen=m-z
            if 2*seen>h:
                if partial and h%2:y+=pz*((m-J-1)**2+(m-J)**2)/2
                else:y+=pz*(m-J)**2
            else:
                f,r=divmod(h-2*seen,3)
                moments=0
                for k in ([f,f+1] if partial and r==2 else [f,f]):
                    missing=h-k
                    moments+=z*missing/h+z*(z-1)*missing*(missing-1)/(h*max(1,h-1))
                y+=pz*moments/2
        out[m]=y*prob*(N+2*m/n)/(m*m*(1-m/n))
    return out

def routines(L,part):
    series=[loss(L,c,h,part) for c in range(C+1) for h in []]
    costs=[];idx=[]
    for c in range(C+1):
        for h in range(max(2*c,2),4*c+20):
            if not part and h%2:continue
            costs.append(loss(L,c,h,part))
            idx.append((c,h))
    base=np.zeros(M+1)
    base[0]=N/(L//2)-.5
    for c in range(C+1,M+1):
        J=math.floor(c*n/(n-L+2*c)+2.4*math.sqrt(c)+4.5)
        base+=loss(L,c,2*J,part)
    return idx,np.array(costs).T,base

def fit(lengths,part=False,verbose=False):
    eqs=[];cols=[];markers=[]
    for i,L in enumerate(lengths):
        idx,cost,base=routines(L,part)
        co=np.zeros((1+(1+C)*len(lengths),len(idx)+1))
        co[0,0]=1;co[1+i*(C+1):1+(i+1)*(C+1),0]=-1
        for j,(c,h) in enumerate(idx):co[1+i*(C+1)+c,j+1]=1
        eqs.append(csr_matrix(co))
        cols.append(np.column_stack((base,cost)))
        markers.extend([(L,-1,0)]+[(L,c,h)for c,h in idx])
    from scipy.sparse import hstack
    eqs=hstack([*eqs,csr_matrix((1+(1+C)*len(lengths),1))],format='csr')
    A=np.column_stack([*cols,-np.ones(M+1)])
    f=so.linprog(np.r_[np.zeros(len(markers)),1.0],A_ub=csr_matrix(A),
         b_ub=np.zeros(M+1),A_eq=eqs,b_eq=np.r_[1.,np.zeros(eqs.shape[0]-1)],method='highs')
    assert f.success
    solution=[(m,p)for m,p in zip(markers,f.x) if p>1.e-6]
    print('partial',part,'len',len(lengths),lengths[0],'worst',round(f.fun,6),'peak', np.where(f.slack[:M+1]<1.e-7)[0],
          'plans',[(L,round(p,5)) for (L,c,h),p in solution if c<0],flush=True)
    if verbose:
        print('full',[(c,h,round(p,5))for (L,c,h),p in solution if c<=9],flush=True)
        print('weights',[(j,round(-p,5)) for j,p in enumerate(f.ineqlin.marginals) if p<-.000001])
        print('loss',np.round(A[:,:-1]@f.x[:-1],3))
    return f.fun,solution

if __name__=='__main__':
    for part in (False,True):
        v=min((fit([L],part)[0],L)for L in range(12_000,16_200,200))
        best=v[1]
        fit([best],part,True)
        fit(list(range(11_000,18_501,250)),part,True)


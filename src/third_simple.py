"""Low-complexity schedule search for a certificate in study 114."""
from functools import lru_cache
from itertools import product
import numpy as np
import scipy.optimize as so
import math,sys
from third_small_lp import M,n,N,loss

@lru_cache(maxsize=None)
def vector(L,c,J):
    return loss(L,c,2*J)

def values(L,J0,a,b):
    f=np.zeros(M+1)
    f[0]=N/(L//2)-.5
    R=n-L
    jobs=[]
    for c in range(M+1):
        J=(10*n*c//(R+2*c)+math.isqrt(c*b*b)+a)//10 if c else J0
        jobs.append(J)
        f+=vector(L,c,int(J))
    return f,jobs

def fit(options,logs=False):
    W=np.array([x[1] for x in options])
    result=so.linprog(np.r_[np.zeros(len(W)),1.],A_ub=np.c_[W.T,-np.ones(M+1)],b_ub=np.zeros(M+1),
      A_eq=np.r_[np.ones(len(W)),0].reshape(1,-1),b_eq=[1.],method='highs')
    if not result.success:raise ValueError(result.message)
    combo=[(options[i][0],p) for i,p in enumerate(result.x[:-1]) if p>1.e-7]
    print('best',result.fun,'n',len(W),len(combo),[(list(map(int,k)),round(p,6)) for k,p in combo],flush=True)
    if logs:print(np.round((W.T@result.x[:-1])[:20],4))
    return combo,result.fun

def coarse(lengths):
    data=[]
    for L in lengths:
        for a,b in product(range(20,51,5),range(15,41,5)):
            for J0 in (3,4,5,6):
                key=(L,J0,a,b)
                data.append((key,values(*key)[0]))
    return data

def reduce(lengths):
    base=coarse(lengths)
    combo,opt=fit(base,True)
    while len(combo)>2:
        data=[(k,values(*k)[0]) for k,p in combo]
        from contextlib import redirect_stdout
        import os
        with open(os.devnull,'w') as f,redirect_stdout(f):
            combo,opt=min([fit(data[:i]+data[i+1:]) for i in range(len(data))],key=lambda v:v[1])
        print('reduced',len(combo),round(opt,5),[(k,round(p,5)) for k,p in combo],flush=True)

def check():
    for values_ in [((11250,3,25,25),(14750,4,30,25),(18000,5,30,30)),((11250,3,25,30),(14750,4,30,30),(18000,5,35,30))]:
        fit([(q,values(*q)[0]) for q in values_],True)

if __name__=='__main__':
    check()
    reduce(list(range(10800,18501,200)))


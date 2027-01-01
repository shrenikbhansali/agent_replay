"""Optional numerical construction of small certificates from the archived tables.

The separate histogram_check.py validates every bound with rational arithmetic.
Usage: python3 -B derive.py OUTPUT.json.gz in this directory. Never overwrites.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
from math import comb
from functools import lru_cache
import gzip
import json
import sys
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy import sparse
from histogram_check import check, weights, SCALE


@lru_cache(None)
def problem(panel):
    t=panel.t
    c,m=np.unique(panel.c, return_counts=True)
    c=c/panel.n
    w=np.array([weights(t,s) for s in panel.grid],float)/np.array([comb(t,s) for s in panel.grid],float)[:,None]
    # Transport the masses c with the prescribed multiplicities to ranks.
    h=len(c)
    eq=sparse.vstack([sparse.kron(sparse.eye(t),np.ones(h)),sparse.kron(np.ones(t),sparse.eye(h))]).tocsr()
    a=sparse.csr_matrix(np.kron(w,c))
    return c,eq,np.r_[np.ones(t),m],sparse.vstack([a,-a]).tocsr()


def derive(panel,i,k,d):
    t=panel.t
    c,eq,rhs,coef=problem(panel)
    v=np.array(panel.shown[i])/10000
    obj=-d*np.kron(np.array(weights(t,k),float)/float(comb(t,k)),c)
    # Leave room for rationalizing the profile away from rounding boundaries.
    tol=0.00005-2.e-8
    last=None
    for method,scale in [('highs-ipm',1024.),('highs-ds',128.),('highs-ipm',8.),('highs-ds',1.)]:
        try:
            return rational(panel,i,k,d,c,eq,rhs,coef,v,obj,tol,method,scale)
        except (ValueError,AssertionError) as exc:
            last=exc
    raise last


def rational(panel,i,k,d,c,eq,rhs,coef,v,obj,tol,method,scale):
    t=panel.t
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', OptimizeWarning)
        res=linprog(obj*scale,coef*scale,(np.r_[v,-v]+tol)*scale,eq,rhs,method=method,
                    options=dict(threads=1,primal_feasibility_tolerance=1.e-8,
                                 dual_feasibility_tolerance=1.e-9))
    assert res.success,(i,k,d,res.message)
    plus,minus=np.split(-res.ineqlin.marginals,2)
    a=[round(float(x)*SCALE) for x in plus-minus]
    x=res.x.reshape(t,len(c)) @ c
    mean=sum(panel.c)/(panel.n*t)
    den=panel.n*10**10
    for alpha in (0,1.e-10,1.e-9,5.e-9,1.e-8):
        sums=[round(float(s)*den) for s in np.cumsum(x*(1-alpha)+mean*alpha)]
        sums[-1]=sum(panel.c)*10**10
        z=[b-a0 for a0,b in zip([0]+sums,sums)]
        try:
            lower=panel.inside(i,k,d,[den,z])
        except AssertionError:
            continue
        assert panel.outside(i,k,d,a)>=lower
        return [a,[den,z]]
    raise ValueError((i,k,d,'rationalization failed'))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    dest=Path(sys.argv[1])
    assert not dest.exists()
    proof={}
    check(proof,derive)
    with dest.open('xb') as out:
        out.write(gzip.compress(json.dumps(proof,sort_keys=True,separators=(',',':')).encode(),mtime=0))

"""Diagnose sensitivity of the first WMT25 binary case, observing dual and feasible primal."""
import numpy as np
import fraction_cone as fc
import fraction_polish as fp
import fraction_real as fr
from esa_studies import stream,SPLIT

def run():
    c=next(stream(SPLIT,'olmo1',11))
    types,w,ms,_=fr.cohorts(c)
    a=.02
    d=fc.dual(types,w,ms,a)
    print('dual',d['sq'],'weights',w,'margins',ms)
    for k in [1.,2.,.5,.1,5.,10.]:
        for floor in [1e-7,1e-6,3e-6,1e-5]:
            ts=[fc.Kind(t.A,k*t.f) for t in types]
            try:
                z=fc.Primal(ts,w,ms,a,floor=floor)
                p=z(full=True,tol=1e-10)
                h=fp.postcheck(p,ts,w,ms)
                print('k',k,'floor',floor,'status',z.prob.status,'raw',max(p['actual'])/k**2,'post',max(h['actual'])/k**2,
                      'gap',max(h['actual'])/k**2-d['sq'],'nom',p['sq']/k**2)
                if k==1.:print('rates',*[np.round(q,7) for q,b in p['qb']])
            except Exception as e:print('error',k,floor,type(e).__name__,str(e)[:100])


if __name__=='__main__':run()

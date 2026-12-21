"""For a one-dimensional fiber recover the robust b at given rates by a scalar concave game."""
import numpy as np
from scipy.optimize import linprog
from scipy.linalg import null_space


def recover(kind,m,q):
    from fraction_cone import risk_table,model_term,worst
    # Frequencies solve A p=m. On a segment the gradient of V along p is
    # given by the risk table at the optimum, by envelope differentiation.
    A=kind.A
    K=null_space(A)
    assert K.shape[1]<=1 and np.all(m>0.) and np.all((q>0.)&(q<1.))
    if K.shape[1]==0:
        p=np.linalg.lstsq(A,m,rcond=None)[0].clip(0.)
        p=p/p.sum()
        ends=(p,p)
    else:
        ends=[]
        for s in [-1.,1.]:
            sol=linprog(s*K.ravel(),A_eq=A,b_eq=m,method='highs')
            assert sol.success
            ends.append(sol.x)
    a,d=ends[0],ends[1]-ends[0]
    assert np.allclose(A@a,m) and np.allclose(A@(a+d),m)
    cols=[];value=[]
    for j in range(kind.k):
        lo=0.;hi=1.;best=None
        for it in range(62):
            x=(lo+hi)/2
            p=(a+x*d).clip(0.)
            risk,h,z=model_term(kind,p,q,return_scores=True)
            b=(1-q[:,None])*h
            surface=risk_table(kind,q,b)[:,j]
            slope=d@surface
            dual=risk[j]
            bound=max(ends[0]@surface,ends[1]@surface)
            if best is None or bound<best[0]:best=(bound,b[:,j],dual)
            if bound-dual<5e-10:break
            if slope>0:lo=x
            else:hi=x
        assert best[0]-best[2]<1e-6*max(1.,best[2]),(j,best)
        cols.append(best[1]);value.append(best[0])
    out=np.stack(cols,axis=1)
    actual=worst(A,m,risk_table(kind,q,out))
    assert np.allclose(value,actual,atol=2e-8)
    return out,actual


def postcheck(primal,types,w,ms):
    actual=0.;pars=[]
    for t,u,m,(q,_) in zip(types,w,ms,primal['qb']):
        b,r=recover(t,m,q)
        actual+=u*r
        pars.append((q,b))
    return {**primal,'actual':actual,'qb':pars}

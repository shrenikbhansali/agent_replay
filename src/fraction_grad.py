"""Independent upper and lower approximations for fixed reference laws.

For a fixed design the risk and its tangent are obtained by inversion alone.
A linear program over the available tangents provides a lower bound for the
full rate simplex, including zero rates. Feasible rates give an upper bound.
"""
import numpy as np
from scipy.optimize import linprog,minimize


def cut(types,w,ms,alpha,laws,qb,rtol=1e-6,atol=1e-8,limit=512):
    from fraction_cone import model_term
    cost=np.concatenate([m*u for m,u in zip(ms,w)])
    idx=np.cumsum([len(m) for m in ms])[:-1]
    d=len(cost)
    floor=1e-8
    best=np.inf
    planes=[]
    store=[]
    k=types[0].k
    def at(q):
        F=np.zeros(k)
        G=[]
        for t,p,m,u,r in zip(types,laws,ms,w,np.split(q,idx)):
            val,h,z=model_term(t,p,r,True)
            delta=(t.A*p)@(z*z)-m[:,None]*(h*h)
            assert np.min(delta)>-1e-6
            G.append(-u*delta.T)
            F+=u*val
        return F,np.concatenate(G,axis=1)
    def safe(q):
        q=np.clip(q,floor,1.)
        if cost@q>alpha:
            q=floor+(q-floor)*((alpha-floor)/(cost@q-floor))
        return q
    def start(q):
        F,_=at(q)
        cons=[dict(type='ineq',fun=lambda u:alpha-cost@u[:d],jac=lambda u:np.r_[-cost,0.]),
              dict(type='ineq',fun=lambda u:u[-1]-at(u[:d])[0],jac=lambda u:np.c_[-at(u[:d])[1],np.ones(k)])]
        a=minimize(lambda u:u[-1],np.r_[q,F.max()],method='SLSQP',jac=lambda u:np.r_[np.zeros(d),1.],
                 bounds=[(floor,1.)]*d+[(0,None)],constraints=cons,options={'ftol':1e-11,'maxiter':150})
        return safe(a.x[:d])
    q=safe(np.concatenate([q for q,b in qb]))
    q2=start(q)
    bestq=None
    for it in range(limit):
        if it==1:q=q2
        F,G=at(q)
        if F.max()<best:best=F.max();bestq=q.copy()
        # F_j(q')>=F_j(q)+G_j(q)·(q'-q)
        planes.extend(np.c_[G,-np.ones(k)])
        store.extend(G@q-F)
        res=linprog(np.r_[np.zeros(d),1.],A_ub=np.vstack([np.r_[cost,0.],np.asarray(planes)]),
             b_ub=np.r_[alpha,store],bounds=[(0.,1.)]*d+[(0.,None)],method='highs',
             options=dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
        if not res.success:raise ArithmeticError(res.message)
        if res.fun>=best-atol-rtol*best:break
        q=safe(.45*res.x[:d]+.55*bestq)
    assert best-res.fun>=-(atol+rtol*best)
    return best,res.fun,it+1,bestq

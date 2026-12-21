import numpy as np
import menu
import missed
import local_game as lg
for a in (23,47):
    case=next(c for c in missed.stream('wmt','olmo1',[a],['24enes']) if c.q==2)
    A,f,g,h,hb=missed.instance(case.q)
    types=[];ms=[];laws=[];weights=[]
    for tab,nu,z in zip(f,case.law,case.count):
        if not z:continue
        t,m,keep,valid=lg.reachable(menu.Kind(A,tab),A@nu)
        if not t.nullity:continue
        types.append(t);ms.append(m);laws.append(nu[keep]);weights.append(z/case.n)
    w=np.array(weights)/sum(weights)
    Q=sum(weights)*lg.dual(types,w,ms)[0]
    d=min(ms[0])*sum(weights)
    print('Q',Q,d)
    for scale in [1,10.,20.,100.,200.]:
        c=[menu.Kind(t.A,t.f*scale) for t in types]
        fit=menu.batch_at(c,w,ms,floor=1e-6)
        b=sum(weights)*np.sqrt(max(0.,fit['value']))/scale
        u=sum(weights)*np.sqrt(max(menu.verify_batch(c,w,ms,fit,tol=.01)))/scale
        G,vs,_=lg.oracle(c,w,ms,laws)
        print(a,scale,b,u,fit['z'][0],G*sum(weights)/scale,vs*sum(weights)/scale)

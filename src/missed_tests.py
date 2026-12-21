import missed as m
import menu
import numpy as np
import math
from scipy.optimize import minimize_scalar


def test():
    rng=np.random.default_rng(57432)
    for q in [2,3]:
        A,f,g,h,hh=m.instance(q)
        types=[menu.Kind(A,v) for v in f]
        for lam in np.r_[np.linspace(0.,1.,7),rng.random(7)]:
            vals=np.array([menu.vector_radius(t,[lam,1-lam])['value'] for t in types])
            r=(q-1)/(2*q)
            assert np.max(abs(vals-[r*math.sqrt(lam),r*math.sqrt(1-lam),m.radius(q,lam)]))<2e-6
        for counts in ([1,1,1],[1,60,200],[10,11,100],[155,2,50]):
            w=np.array(counts)/sum(counts)
            goal=r*(np.hypot(w[0],w[1])+w[2])
            mu=[np.full(2*q,.5/q)]*3
            batch=menu.batch_at(types,w,mu)
            moments=menu.verify_batch(types,w,mu,batch)
            assert abs(math.sqrt(batch['value'])-goal)<2e-6
            assert abs(math.sqrt(max(moments))-goal)<2e-6
            info=m.certify(counts,q)
            assert info['Q_lo']-1e-13<=goal<=info['Q_hi']+1e-13
            assert info['C_hi']-info['C_lo']<1e-8
            xs=np.linspace(0,np.pi/2,10001)
            vals=m.value(w,q,xs)
            assert vals.max()<=info['C_hi']+1e-13
            loc=xs[np.argmax(vals)]
            val=-minimize_scalar(lambda x:-m.value(w,q,x),bounds=(max(0,loc-.001),min(np.pi/2,loc+.001)),method='bounded',options={'xatol':1e-12}).fun
            assert info['C_lo']-2e-12<=val<=info['C_hi']+2e-12,(counts,val,info)
            if q==3:assert info['C_hi']<info['Q_lo']
            print('PASS',q,counts,info['C_lo'],info['C_hi'],goal)
        for _ in range(30):
            counts=rng.integers(0,15,size=3)
            if not sum(counts):continue
            w=counts/sum(counts)
            info=m.certify(counts,q,L=1024)
            assert 0<info['C_lo']<=info['C_hi']<=info['Q_hi']
            val=m.value(w,q,np.linspace(0,np.pi/2,50001))
            assert val.max()<info['C_hi']+1e-13
    print('PASS integer grid bounds, radius, primal, dual, uniform-law batch, LP lines and degeneracies')


if __name__=='__main__':test()

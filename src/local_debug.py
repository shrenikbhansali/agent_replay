import local_game as l
import numpy as np
from prior.local_game_v1 import dual as old
for k in [8,6]:
    t,m=l.star(k)
    c=l.Common(t,m)
    for x in [np.ones(k)/np.sqrt(k),np.eye(k)[0],np.sqrt(np.random.default_rng(k).dirichlet(np.ones(k)))]:
        d=c(x)
        v,a,u=old([t],[1.],[m],common=True,x=x)
        p,z,e=u[0]
        print(k,x,'common',d,'primal',l.fixed_X(t,m,x),'dual',v,'diff',d-v,'per',np.sum(t.f*z,axis=0))
l.random_checks()

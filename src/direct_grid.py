from stats_io import *
import direct as di
import square as sq

for pc in (2,5,10,25):
    a=di.Direct(pc/100,True)
    b=di.Direct(pc/100,False)
    l=sq.Library(pc,'reg')
    z=np.load(RES/f'square/reg_{pc}.npz')
    print(pc,z.files,'worst',a.Q.max(), 'max dual gap',np.max(a.Q-a.v))
    assert np.min(a.Q-a.v)>-1e-9
    print('max product gap',np.max(b.Q-a.Q))
    np.savez_compressed(RES/f'direct/reg_{pc}.npz',weights=a.weights,coef=a.coef,Q=a.Q,v=a.v,t=a.t,
        product_weights=b.weights,product_coef=b.coef,product_Q=b.Q)

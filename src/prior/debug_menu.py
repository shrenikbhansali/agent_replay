from menu import *
rng=np.random.default_rng(937)
for m in (1,2,6,20):
 for k in (1,2,4,7):
  for t in range(4):
   v=rng.random((m,k))**2
   v[rng.random(v.shape)<.43]=0
   w=rng.dirichlet(np.ones(m))
   r=allocation(v,w)
   if r['upper']-r['lower']>1e-5:
    print(m,k,t,r,w,v)

"""Verify the screening search independently against every integer and all completed v1 results."""
import sent_risk as r
import numpy as np
import time
rng=np.random.default_rng(991839)
for _ in range(600):
    n=int(rng.integers(8,250))
    t,m=sorted(rng.integers(n+1,size=2))
    B=int(rng.integers(0,n+1))
    h,v=r.screen_search(n,t,m,B)
    hs=np.arange(int(B==0),n)
    actual=r.fixed_screen(n,t,m,B,hs)
    assert abs(v-actual.min())<1.e-7,(n,t,m,B,h,v,actual.min())
print('600 full-search small instances passed')
num=0;maxdiff=0;start=time.monotonic()
for p in sorted((r.io.RES/'sentiment').glob('replay_*.csv')):
    for row in r.io.csv_rows(p):
        if row['method']!='oracle_screen':continue
        n,t,m,B=[int(row[v]) for v in ['n','t','m','B']]
        h,v=r.screen_search(n,t,m,B)
        before=float(row['mse'])*n*n
        diff=abs(v-before)
        maxdiff=max(maxdiff,diff)
        assert diff<1.e-5,(row,v,diff)
        num+=1
    print(p.name,num,'elapsed',time.monotonic()-start)
print(num,maxdiff)

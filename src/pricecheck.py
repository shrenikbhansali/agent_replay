"""387. Check the counterfactual inclusion formula by enumerating full target records.
Uses every order and subset of offered tasks, across independently drawn public eligibility functions."""
from frontier import price,controller,direct,constant
from rescuebound import distance
from rescuecheck import oracle
import numpy as np,collections,itertools,math
def exact(w,z,a,b,m,nested):
    valid=[i for i,x in enumerate(w)if x.sum()]
    out=collections.Counter();q=np.zeros(len(w))
    for i in range(len(valid)+1):
        weight=a**i*(1-a)**(len(valid)-i)/math.factorial(i)
        for p in itertools.permutations(valid,i):
            P=tuple((u,int(np.argmax(w[u])))for u in p[:b])
            R=tuple((u,int(np.argmax(w[u])))for u in p[:b if nested else len(p)]if z[u][np.argmax(w[u])])[:m]
            out[P,R]+=weight
            for u,j in set(P)|set(R):q[u]+=weight
    return out,q
def check():
    rng=np.random.default_rng(387)
    n=0;tvn=0;e=0.
    for T in range(1,6):
        for rep in range(45):
            k=rng.integers(1,4,size=T)
            w=[np.eye(m+1,dtype=int)[rng.integers(m+1),:m]for m in k]
            z=[rng.integers(2,size=m).astype(bool)for m in k]
            a=rng.choice([1/3,.15,.04]);B=int(rng.integers(0,T+1));M=int(rng.integers(0,T+1))
            x=price(w,z,a,B,M,True);y=price(w,z,a,B,M,False)
            P,R=[exact(w,z,a,B,M,v)[0]for v in (False,True)]
            tv=sum(abs(P[t]-R[t])for t in set(P)|set(R))*.5
            assert abs(x.metrics['tv']-tv)<1.e-8
            tvn+=1
            for u in range(T):
                for j in range(len(w[u])):
                    z2=w.copy()
                    z2[u]=np.eye(len(w[u]),dtype=int)[j]
                    for dep,t in [(False,x),(True,y)]:
                        p=exact(z2,z,a,B,M,dep)[1][u]
                        assert abs(p-t.p[u][j])<1.e-8,(p,t,u,j)
                        e=max(e,abs(p-t.p[u][j]));n+=1
        print('checked',T,n,tvn,e,flush=True)
    print('verified',n,tvn,e)
if __name__=='__main__':check()

"""Enumerate a trial where every disclosure can change the next proposed switch."""
import itertools,collections,math,sys
from fractions import Fraction
import numpy as np
from rank433 import maximum
def run(w,keys,kind):
    left=list(range(len(w)));x=0;steps=[]
    # Two directions, one can also drop a switch or omit it until another is chosen.
    while left:
        t=left.pop((x*5+len(left)+kind)%len(left))
        rev=(x+kind)%2
        skip=bool(kind and (2*x+t)%5==2)
        # The choice is already committed before accessing its assignment.
        mark=keys[t];a,b=w[t]
        s=((mark==0)-(mark==1))*(1-2*rev)
        g=(mark==2)*(b-a)*(1-2*rev)
        if not skip:steps.append((s,g))
        x=7*x+3*mark+t+13
    return steps
def every(N):
    counts=collections.Counter()
    W=((0,0),(0,1),(1,0),(1,1))
    for n in range(1,N+1):
        dens=1<<n
        avg=[np.array([sum(m[i:])for i in range(n+1)],np.int64)for m in [maximum(n,L)for L in (0,2,3)]]
        cost=np.array([[i//L if L else 0 for i in range(n+1)]for L in (0,2,3)])
        for w in itertools.product(W,repeat=n):
            ls=[tuple(i for i,u in enumerate(z)if not u)+(2,)for z in w]
            for kind in (0,1):
                peak=np.zeros((3,n+1),np.int64);bias=0;paths=0;look=0
                for js in itertools.product(*ls):
                    p=run(w,js,kind);paths+=1;e=0;s=0;err=[0];halt=False
                    for a,b in p:
                        s+=a;e+=a-b;err.append(e)
                        if not halt:bias+=a-b
                        halt|=s>=1
                        if a==1:look+=a-b
                    high=(np.array(err)[None,:]-cost[:,:len(err)]).max(1)
                    peak[[0,1,2],high]+=1
                assert bias==0
                rev=np.flip(np.cumsum(peak[:,::-1],axis=1),1)
                assert (rev*dens<=np.stack(avg)*paths).all()
                if kind==0 and w==((0,0),)*n:assert look>0
                counts['paths']+=paths;counts['adaptations']+=1;counts['tails']+=n*3
        # For each set of tried positions the pilot error is exactly a walk.
        for y in itertools.product(range(2),repeat=n):
            d=collections.defaultdict(collections.Counter)
            for J in itertools.product(range(3),repeat=n):
                tries=tuple(j!=2 for j in J)
                # New version depends on the actual identities of approved old attempts.
                choice=sum((i+1)*v for i,(j,v)in enumerate(zip(J,y))if j==0)
                Y=[(choice+int(z)+i)%2 for i,z in enumerate(y)]
                score=sum((2*Y[i]-1)if j==1 else (1-2*y[i])if j==0 else 0 for i,j in enumerate(J))
                real=sum(Y[i]-y[i]for i,j in enumerate(J)if j==1)
                d[tries][score-2*real]+=1;counts['pilot_paths']+=1
            for mask,v in d.items():
                k=sum(mask)
                assert v=={2*i-k:math.comb(k,i)for i in range(k+1)}
                counts['pilot_equalities']+=1
        print(n,dict(counts),flush=True)
if __name__=='__main__':every(int(sys.argv[1]))

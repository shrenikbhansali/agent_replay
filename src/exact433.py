"""Small-world checks and exact calibrations for the ranked pending-work theorem."""
from rank433 import *
from itertools import product,combinations_with_replacement
from collections import Counter
import time
def paths(n):
    signs=np.array(list(product((-1,1),repeat=n)))
    return signs,signs.cumsum(1)
def witness(R,b):
    yes=R>=b
    first=np.where(yes.any(1),yes.argmax(1)+1,0)
    times=sorted(set(first)-{0})
    choices=[];gain=0
    for j in times:
        val=int(b[j-1])
        d=j-len(choices)
        assert (val-gain+d)%2==0 and 0<=val-gain<=d
        k=(val-gain+d)//2
        choices.extend([1]*k+[-1]*(d-k))
        gain=val
    choices.extend([-1]*(len(b)-len(choices)))
    v=np.cumsum(choices)
    score=v+R;pending=v-R
    assert np.all((score%2==0)&(pending%2==0))
    assert np.array_equal(first>0,((score>=2*b)&(pending<=0)).any(1))
    return int((first>0).sum())
def sharp():
    tot=positive=skipped=reflection=0
    for n in range(1,9):
        e,R=paths(n)
        assert tuple(backward([0]*(n+1)))==tuple(reflect(n))
        M=np.maximum(0,R.max(1));assert list(np.bincount(M))==reflect(n)
        for s in range(1,n+2):
            assert (M>=s).sum()==(R[:,-1]>=s).sum()+(R[:,-1]>s).sum()
            reflection+=1
        for bb in combinations_with_replacement(range(1,n+2),n):
            b=np.asarray(bb)
            m=witness(R,b)
            a=[0]+[x-int(b[0])for x in bb]
            z=backward(a)
            assert sum(z[bb[0]:])==m
            top=np.maximum((R-a[1:]).max(1),0)
            assert list(np.bincount(top))==z
            tot+=1;positive+=int(m>0)
            if n<=5:
                for k in product((0,1),repeat=n):
                    flag=((e*np.array(k)).cumsum(1)>=b).any(1)
                    assert flag.sum()<=m
                    skipped+=1
    print('all boundaries',tot,'positive',positive,'masked walks',skipped,'reflection',reflection,flush=True)
def grouped():
    rng=np.random.default_rng(433)
    count=masks=0
    for n in range(3,11):
        e,R=paths(n)
        for i in range(75):
            d=list(map(int,rng.multinomial(n,[.3,.4,.3])))
            L=list(map(int,rng.integers(0,6,3)))
            fun=lambda rows: sum(np.maximum(0,(rows[:,sum(d[:j]):sum(d[:j+1])].cumsum(1)-
                penalty(d[j],L[j])[1:]).max(1))for j in range(3)if d[j]>0)
            v=fun(e);z=combined(list(zip(d,L)))
            assert list(np.bincount(v))==z
            for _ in range(4):
                k=rng.integers(0,2,n);w=fun(e*k)
                assert all(sum(w>=h)<=sum(z[h:])for h in range(1,len(z)+1))
                masks+=1
            count+=1
    print('group laws',count,'thinning',masks,flush=True)
def examples():
    for n in (12,50,100,500,1000,2800):
        tic=time.monotonic()
        j=int(.15*n)
        L=slope(j)
        flat=maximum(n,0)
        line=maximum(n,L)
        u=combined([(k,slope(int(.15*k)))for k in [n//3,n//3,n-2*(n//3)]])
        alpha=Fraction(1,20);b=cutoff(line,alpha)
        assert tail(line,b)<=alpha<tail(line,b-1)
        print('n',n,'anchor',j,'flat',cutoff(flat),'L',L,'line',b,'near',b+j//L,'three',cutoff(u),
               'sec',round(time.monotonic()-tic,3),flush=True)
if __name__=='__main__':
    sharp();grouped();examples();print('OK')


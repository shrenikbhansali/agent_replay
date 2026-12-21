"""311. Exact two-comparison witnesses and high-dimensional checks without learned data."""
from fractions import Fraction as R
from itertools import product
from pathlib import Path
from collections import Counter
import math,time,hashlib,json,numpy as np
ROOT=Path(__file__).resolve().parents[1]
I=((R(1),R(0)),(R(0),R(1)))
def add(x,y):
    return tuple(tuple(a+b for a,b in zip(u,v))for u,v in zip(x,y))
def scale(x,s):return tuple(tuple(s*a for a in r)for r in x)
def mult(x,y):return tuple(tuple(sum(a*b for a,b in zip(u,v))for v in zip(*y))for u in x)
def col(x,y):return ((R(x),),(R(y),))
def inv(x):
    (a,b),(c,d)=x
    q=a*d-b*c
    assert q>0
    return ((d/q,-b/q),(-c/q,a/q))
def kernels(n):
    for a,b in product(range(n+1),repeat=2):
        u=math.isqrt(a*b)
        for v in range(-u,u+1):yield ((R(a),R(v)),(R(v),R(b)))
def reason(P,M):
    a,b=P[0];s,t=M[0]
    if t>0:return 'memory'
    if b>0:return 'program'
    if s*b>a*t:return 'coupling'
    return 'pass'
def switch(P):return tuple(tuple(reversed(x))for x in reversed(P))
def positive(a):return min(k[0]for k in a)>0
def signs(P,M):
    return (reason(P,M),reason(switch(P),switch(M)))
def witness(P,M):
    cause=reason(P,M);a,b=P[0];s,t=M[0]
    assert cause!='pass'
    portable=cause!='memory'
    if not portable:
        h=R(1)+abs(t+2*b+b*M[1][1])/(a*t) if a*t else R(1)
    elif b>0:h=b/(2*(1+abs(t*a-s*b)))
    else:h=(abs(b)+1)/(s*b-t*a)
    assert h>0
    C=((h,R(0)),(R(0),R(1)))
    T=add(I,mult(M,C))
    base=add(T,mult(P,C))
    for k in range(32):
        alpha=R(1,2**k)
        H=add(base,scale(mult(mult(P,C),T),alpha))
        x=inv(H);y=mult(T,x)
        J=y if portable else x
        if J[0][1]<0:break
    else:raise ValueError((P,M))
    v=col(-J[0][1]/(2*(1+abs(J[0][0]))),1)
    assert positive(v) and mult(J,v)[0][0]<0
    b=col(1,1)if not portable else mult(inv(T),col(1,1))
    assert positive(b)and positive(mult(T,b))
    e=mult(H,b)
    # A finite, strictly positive improvement on both margins in (-1,1), target r=1/2.
    z=1/(8*(1+max(abs(v[0])for v in e)))
    b=scale(b,z);e=scale(e,z)
    j=(x,y)
    maxfactor=max([abs(mult(m,v)[i][0]/mult(m,e)[i][0]) for m in j for i in (0,1)]+[v[0][0],v[1][0]])
    step=1/(8*(1+maxfactor))
    m0=add(col(R(1,2),R(1,2)),scale(e,-1));m1=add(m0,scale(v,step))
    # Verify first-order equations directly on the actual positive parts of both hinge losses.
    def optimal(m):
        deficit=add(col(R(1,2),R(1,2)),scale(m,-1))
        u=mult(x,deficit);w=mult(y,deficit)
        assert positive(u)and positive(w)
        p=add(m,mult(P,mult(C,add(u,scale(w,alpha)))))
        l=add(p,mult(M,mult(C,u)))
        for val,err in [(p,w),(l,u)]:assert add(val,err)==col(R(1,2),R(1,2))
        return (l,p)
    lo,hi=optimal(m0),optimal(m1)
    assert all(-1<m0[i][0]<m1[i][0]<1 for i in range(2))
    assert lo[int(portable)][0][0]>hi[int(portable)][0][0]
    return k,float(lo[int(portable)][0][0]-hi[int(portable)][0][0])
def exact(n=3):
    K=list(kernels(n));stats=Counter();max_k=0;min_drop=1;tested=0
    for P,M in product(K,K):
        a,b=signs(P,M)
        if a==b=='pass':
            stats['pass']+=1
            for c,d,h,k in [(R(1),R(0),R(5),R(2)),(R(3),R(11),R(0),R(1)),(R(2),R(7),R(9),R(4))]:
                C=((c,R(0)),(R(0),d));B=((h,R(0)),(R(0),k))
                T=add(I,mult(M,C))
                L=inv(add(T,mult(P,add(C,mult(B,T)))))
                assert all(v>=0 for Q in (L,mult(T,L))for row in Q for v in row),(P,M,C,B)
                tested+=1
            continue
        if a=='pass':P,M=switch(P),switch(M);a=b
        k,z=witness(P,M)
        max_k=max(max_k,k);min_drop=min(min_drop,z)
        stats[a]+=1
    return dict(kernels=len(K),pairs=len(K)**2,safe_matrices=tested,pass_or_finite_witness=dict(stats),max_halvings=max_k,min_drop=min_drop)
def random_check():
    r=np.random.default_rng(311)
    weak=0.;peak=0.;runs=0;identity=0.;unseen=0
    for n in (1,2,4,7,16,27):
        for i in range(180):
            # Weighted graph Laplacian, arbitrarily many zero rows, an optional diagonal and extra negative correlations.
            A=np.triu(r.random((n,n))*r.integers(0,2,(n,n)),1)
            K=A+A.T
            K*=np.outer(*(2*[r.integers(0,2,n)]))if i%3==0 else 1.
            M=np.diag(K.sum(1))-K
            if i%3==1:M+=np.eye(n)
            P=r.random()*M
            if i%4:
                # Scale by a constant and put a separate block on zero rows.
                z=np.where(M.diagonal()==0)[0]
                Q=np.triu(r.random((len(z),len(z))),1)
                Q+=Q.T
                P[np.ix_(z,z)]+=np.diag(Q.sum(1))-Q
            assert np.all(P*M.diagonal()[:,None]<=M*P.diagonal()[:,None]+1.e-10)
            c=10.**r.uniform(-2.,2.,n)*r.integers(0,2,n)
            b=10.**r.uniform(-2.,2.,n)*r.integers(0,2,n)
            I=np.eye(n)
            T=I+M*c
            X=np.linalg.inv(T+P@(np.diag(c)+b[:,None]*T))
            Y=T@X
            weak=min(weak,X.min(),Y.min())
            assert weak>-1.e-9
            program=-r.random(n);stored=-program-r.random(n)
            assert np.min(-program@(c[:,None]*X+b[:,None]*Y))>=-1.e-8
            assert np.min(-(program+stored)@(c[:,None]*X)-program@(b[:,None]*Y))>=-1.e-8
            unseen+=2*n
            # Finite rewrite bounds with arbitrary correlated exposure features, including mixed signs.
            D=r.normal(size=(n,2*n))
            D=np.vstack((D,D*np.r_[np.ones(n),np.zeros(n)]))
            W=np.r_[c,b];d=np.tile(r.normal(size=n),2)
            G=np.diag(r.uniform(.1,3,2*n))
            v=-np.linalg.solve(G+D.T@(W[:,None]*D),D.T@(W*d))
            first=W@(d*d);second=W@((d+D@v)**2)+W@((D@v)**2)+2*v@G@v
            identity=max(identity,abs(first-second)/max(1.,first))
            peak=max(peak,math.sqrt((v@G@v)/max(first,1.e-50)))
            runs+=1
    assert peak<=.5+1.e-10 and identity<1.e-10
    return dict(runs=runs,weakest=weak,new_entries=unseen,peak=peak,relative=identity)
if __name__=='__main__':
    t=time.monotonic()
    small=exact(4);print(small,flush=True)
    large=random_check();print(large,flush=True)
    path=ROOT/'results'/'skills'/'graphs'/'rewrite311.json'
    path.write_text(json.dumps(dict(exact=small,random=large,src=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
    print('verified',time.monotonic()-t,flush=True)

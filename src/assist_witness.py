"""Lower witnesses for two observed full News Commentary tables.

Treat the precise binary64 covariates in the frozen file as rational
numbers. Verify feature geometry by Gauss-Jordan and integer dot products.
The lower probabilities concern the randomized design, not the population.
"""
from fractions import Fraction as F
from math import prod,comb,lcm
import stats_io as io
from news_law import table
from assist_features import get_features
import stopped_audit as st
n=50000
d=7
row=20309

def encoded():
    x=get_features(3).tolist()
    D=max(a.as_integer_ratio()[1]for v in x for a in v)
    # Binary64 denominators are powers of two.
    a=[]
    for v in x:
        b=[]
        for y in v:
            u,t=y.as_integer_ratio();assert D%t==0
            b.append(u*(D//t))
        a.append(b)
    return a

def gram(x,omit=None):
    A=[[0]*d for j in range(d)]
    for i,v in enumerate(x):
        if i==omit:continue
        for j,z in enumerate(v):
            for k,u in enumerate(v):A[j][k]+=z*u
    return A

def inv(A):
    tmp=[list(map(F,v))+[F(j==i)for j in range(d)]for i,v in enumerate(A)]
    for i in range(d):
        r=tmp[i][i]
        assert r>0
        tmp[i]=[u/r for u in tmp[i]]
        for j in range(d):
            if j==i:continue
            f=tmp[j][i]
            tmp[j]=[u-f*v for u,v in zip(tmp[j],tmp[i])]
    return [t[d:]for t in tmp]

def dot(x,y):return sum(i*j for i,j in zip(x,y))
def mult(A,y):return [dot(x,y)for x in A]
def levermax(x,V,ordinary=True):
    D=lcm(*(v.denominator for r in V for v in r))
    B=[[int(D*v) for v in r] for r in V]
    vals=[(dot(v,mult(B,v)),i) for i,v in enumerate(x)if not ordinary or not v[5]]
    k,i=max(vals)
    return F(k,D),i

def quota(m):
    assert 1<=m<32
    l=n-m
    weights=Q=H=P=0
    for c in range(m+1):
        for r in range(3):
            s=n-2*c-r;k=s-c
            if k>l:continue
            w=F(comb(s,c)*comb(n-s,m-c),comb(n,m))
            if r:w*=F(m-c,n-s)
            if not w:continue
            weights+=w
            Q+=w*(F(n*c,s)-m)**2
            H+=w*F(n*n*c*(m-c),s*s*max(m-1,1))
            P+=w*F(n*n*k*(l-k),s*s*(l-1))
    assert weights==1
    return Q,H,P

def projection(x,V,y,z):
    rhs=[sum(x[i][j]for i in z)for j in range(d)]
    coef=mult(V,rhs)
    rss=F(len(z))-dot(coef,rhs)
    m=len(y);l=n-m
    errors=[int(i in z)-dot(x[i],coef)for i in y]
    u=sum(errors);v=sum(r**2 for r in errors)
    Q,H,L=quota(m)
    return rss,Q*(u/m+u/l)**2+H*(v/m-(u/m)**2)+L*((rss-v)/l-(u/l)**2)

def read(sid):
    xy=table(sid,3)
    hits=set(i for i,j in enumerate(xy[0])if j)
    first=set(i for i in hits if not xy[1,i])
    second=set(i for i in hits if not xy[2,i])
    return hits,first,second

def main():
    x=encoded()
    full=inv(gram(x));sub=inv(gram(x,row))
    g=dot(x[row],mult(full,x[row]))
    h=dot(x[row],mult(sub,x[row]))
    assert h==g/(1-g)
    maxord,i=levermax(x,sub)
    print('leverage',float(g),'row norm after deletion',float(h)**.5,
          'ordinary max after deletion',i,float(maxord),float(maxord)**.5)
    assert g>F(983,1000)and h<8**2
    y,z,t=read(2)
    assert y==z=={row} and not t
    rss,base=projection(x,full,y,z)
    assert rss==1-g
    # Pilot and sum quota both miss this mark with probability 2/n.
    # Pilot if the hit is in the last two, even with extension (no profile).
    assert st.reserve(st.length(16384,0),0)==2
    price=F(2,n)/base
    print('sid2 rss',float(rss),'one oracle upper',float(base),'ratio lower',float(price))
    assert price>58

    y,z,t=read(4)
    negatives={i for i,v in enumerate(x)if v[5]}
    assert len(negatives)==6 and y<=negatives and len(y)==4 and z==y-{row}and len(t)==1
    assert row not in t
    l0=max(st.length(16384,H) for H in range(4))
    deviation=0
    for H in range(4):
        L=st.length(16384,H)
        assert st.reserve(L,3)==8 and L>=8
        q=F(*st.total(16384,H,L,3,8,3))
        assert 3<=q<=F(30006,10000)
        deviation=max(deviation,abs(q/3-1),abs((n-q)/(n-9)-1))
    assert deviation<F(1,5000)
    prob=F(6,n)*F(comb(n-l0,5),comb(n-1,5))
    print('event',l0,float(prob),'max weight deviation',float(deviation))
    assert prob>F(118,1000000)
    # Orthonormalize with all rows except the influential one. Then remove
    # any five ordinary rows. Each squared norm by the previous check.
    assert maxord<=F(1,400)
    a=F(1,5000);loss=F(5,400)
    summary=[]
    for j,zz in enumerate([z,t],1):
        rhs=[sum(x[i][k] for i in zz)for k in range(d)]
        loo=dot(x[row],mult(sub,rhs))
        rss,v=projection(x,full,y,zz)
        # LS fit on all but row. Norm and residual each <=sqrt(|zz|).
        root=F(7,4) if len(zz)==3 else F(1)
        assert root**2>=len(zz)
        perturb=root*(a+loss)/(1-a-loss)
        # Predicted total error = prediction on missing rows (all z=0)
        # plus sum of unweighted residuals on the sample. Weighted residual
        # sum equals zero, hence the latter is bounded by Cauchy. The norm
        # of fitted residual is <=sqrt((1+a)/(1-a))*root <=1.001*root.
        assert F(1001,1000)**2>=(1+a)/(1-a)and 224**2>=n
        bound=loo-8*perturb-F(5,20)*(root+perturb)-a*224*F(1001,1000)*root
        low=prob*bound*bound
        upper=loo+8*perturb+F(5,20)*(root+perturb)+a*224*F(1001,1000)*root
        print(j,'rss',float(rss),'LOO',float(loo),'error range',float(bound),float(upper),
               'MSE lower',float(low),'oracle upper',float(v),'factor',float(low/v))
        assert bound> (F(15,2) if j==1 else F(7,2))
        summary.append(dict(side=j,probability=prob,leverage=g,other=maxord,loo=loo,lower=bound,
                            upper=upper,mse=low,oracle_upper=v,ratio_lower=low/v))
    io.write('assist/witness.csv',summary)

if __name__=='__main__':main()

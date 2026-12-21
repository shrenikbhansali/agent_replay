"""Checks on synthetic tables for the round hierarchy (79, 81, 84).

One predecessor of price W. Its errors occur only where Y errs, so R=m.
All constants multiply count MSE by n/m**2. Sampling SE concerns numerical
integration over schedules. Exact enumeration is used for rare fixed counts.
"""
import math,sys
from functools import lru_cache
import numpy as np
import batches as b
import batch_moments as bm
import sentinel_moments as sm
import dense
import stats_io as io


@lru_cache(maxsize=30000)
def hyper(n,m,s):
    """Small m exact supports. Relative recurrence avoids factorial cancellation."""
    n,m,s=map(int,(n,m,s))
    lo=max(0,m-(n-s));hi=min(m,s)
    a=np.arange(lo,hi+1,dtype=np.int64)
    z=a[:-1].astype(float)
    ratio=(m-z)*(s-z)/((z+1)*(n-m-s+z+1))
    val=np.r_[0,np.cumsum(np.log(ratio))]
    mass=np.exp(val-val.max())
    mass/=mass.sum()
    assert abs(mass@a-m*s/max(1,n))<=1.e-10
    return a,mass


def singleton(n,W,B,t=1):
    """Closed form n times MSE on one positive."""
    if B==4:
        l=int(b.tail_size(n,W,b.pilot(n,W),0))
        return t*W*l/(l-W)
    if B==2:l,h=n,b.two_parameters(n,W)
    else:
        l,d,alpha=b.three_parameters(n,W)
        h=int(b.three_reserve(W,l,d,alpha,0))
    s=l-h;extra=max(0,h-W)
    # For the hit in this block use the squared errors off the conditional mean.
    return ((h*t-.5*extra)**2/s+extra*(.5-t)**2+(h-extra)*t**2)


def exact23(n,m,t,W,B):
    if B==2:l=n
    else:l,d,alpha=b.three_parameters(n,W)
    v=f=0.
    for c,p0 in zip(*hyper(n,m,n-l)):
        h=b.two_parameters(n,W) if B==2 else int(b.three_reserve(W,l,d,alpha,c))
        a,p=hyper(l,m-c,l-h)
        val,bias,_=sm.mse(m,[t],l,h,c,a,W,B==2 or c<d)
        f+=p0*(p@bias[:,0]);v+=p0*(p@val[:,0])
    assert abs(f)<1.e-10
    return max(0.,float(v))


def exact4(n,m,t,W):
    p=b.pilot(n,W)
    v=0.
    for H,p0 in zip(*hyper(n,m,p)):
        N=n-p
        if H/p<=b.threshold(n):
            L=int(b.tail_size(n,W,p,H))
            for k,p1 in zip(*hyper(N,m-H,N-L)):
                c=k+H
                h=int(b.sparse_reserve(n,W,H,L,c))
                a,p2=hyper(L,m-c,L-h)
                j=np.minimum(c+a,h//W)
                z=bm.sparse_mse(m,[t],L,h,c,a,j)[:,0]
                v+=p0*p1*(p2@z)
        else:
            left=m-H
            for f,p1 in zip(*hyper(m,t,H)):
                r=float(b.rate(H/p,[f/H],n,W))
                s=int(b.screen_size(n,W,p,H,r))
                cap=(N-W*H-s)//W
                v+=p0*p1*N**2*float(dense.screen(N,t-f,left,s,cap))
    return max(0.,float(v))


def exact(n,m,t,W):
    return [exact23(n,m,t,W,B) for B in (2,3)]+[exact4(n,m,t,W)]


def sampled(n,m,t,W,reps,seed):
    """Sample count histories. Average out all predecessor subsamples."""
    rng=np.random.default_rng(seed)
    s=sm.sample(rng,n,m,[t],W,reps)
    values=[v['mse'][:,0] for v in s.values()]
    assert len(values)==2
    p=b.pilot(n,W);N=n-p
    H=bm.hg(rng,n,m,p,reps)
    good=H/p<=b.threshold(n)
    sub=H[good]
    out=np.zeros(reps)
    if len(sub):
        L=b.tail_size(n,W,p,sub)
        c=sub+bm.hg(rng,N,m-sub,N-L)
        h=b.sparse_reserve(n,W,sub,L,c)
        a=bm.hg(rng,L,m-c,L-h)
        out[good]=bm.sparse_mse(m,[t],L,h,c,a,np.minimum(c+a,h//W))[:,0]
    H=H[~good]
    if len(H):
        f=bm.hg(rng,m,t,H)
        r=b.rate(H/p,(f/H)[:,None],n,W)
        s=b.screen_size(n,W,p,H,r)
        cap=(N-W*H-s)//W
        left=m-H
        v=bm.hg(rng,N,left,s)
        out[~good]=bm.prefix_mse(N,left,(t-f)[:,None],s,v,np.minimum(v,cap))[:,0]
    values.append(out)
    for v in values:
        assert v.min()>=-1.e-6
    return [(float(v.mean()),float(v.std(ddof=1)/np.sqrt(reps))) for v in values],float(good.mean())


def constants(n,W):
    return [math.sqrt(W*n)/4,W*math.log(n)/math.log(math.log(n))/4,W]


def grid(n,W,reps):
    assert n>=8*W
    for m in sorted(set([1,2,3,5,10,20,math.ceil(n**.4),math.ceil(n*b.threshold(n)),
                     math.ceil(2*n*b.threshold(n)),math.ceil(n**.75),n//10,n//2,n])):
        for t in sorted(set([0,m//2,m])):
            seed=[847901,n,W,m,t]
            small=m<=20
            if small:
                results=[(v,0.) for v in exact(n,m,t,W)]
                H,p=hyper(n,m,b.pilot(n,W))
                sparse=p[H/b.pilot(n,W)<=b.threshold(n)].sum()
            else:results,sparse=sampled(n,m,t,W,reps,seed)
            for B,((mse,se),const) in enumerate(zip(results,constants(n,W)),2):
                loss=mse*n/m**2
                if m==1:np.testing.assert_allclose(loss,singleton(n,W,B,t),rtol=5.e-10,atol=1.e-12)
                out=dict(n=n,W=W,m=m,t=t,b=B,loss=loss,se=se*n/m**2,asymptotic=const,
                         ratio=loss/const,ratio_se=se*n/m**2/const,
                         sparse=sparse if B==4 else '',reps=0 if small else reps,seed='' if small else str(seed))
                yield out


def one():
    table=[]
    for W in [1,2,20]:
        for j in [2,3,4,5,6,7,8,9,12,16,20,24,30,40,50,60,80,100,150,200,250]:
            n=10**j
            if n<8*W:continue
            # Compute beyond int64 analytically. Threshold branch uses H=0.
            for B,constant in enumerate(constants(n,W),2):
                if n<=10**9:
                    loss=singleton(n,W,B)
                    np.testing.assert_allclose(exact(n,1,1,W)[B-2]*n,loss,rtol=1.e-9)
                else:
                    if B==4:
                        p=math.isqrt(math.isqrt(n**3))
                        L=max(2*W,math.ceil(n**(1/3)),(4*W*n+p-1)//p)
                        loss=W*L/(L-W)
                    elif B==2:
                        h=math.isqrt(W*n-1)+1
                        loss=((h+W)/2)**2/(n-h)+(h-W)/4+W
                    else:
                        l,d,alpha=b.three_parameters(n,W)
                        h=W*d
                        loss=((h+W)/2)**2/(l-h)+(h-W)/4+W
                table.append(dict(n=n,W=W,b=B,power=j,singleton=loss,asymptotic=constant,ratio=loss/constant))
    io.write('rounds/singleton.csv',table)


def merge():
    one()
    grid=[r for w in [1,2,20] for r in io.csv_rows(io.RES/f'rounds/synthetic_{w}.csv')]
    io.write('rounds/synthetic.csv',grid)
    leaders=[]
    for k,q in io.group(grid,['W','n','b']).items():
        leader=max(q,key=lambda v:float(v['loss']))
        leaders.append(leader)
        if int(k[1]) in (2000,20000000):
            print(k,'scaled MSE',*(leader[key] for key in ['m','t','loss','se','ratio']))
    io.write('rounds/grid_max.csv',leaders)


if __name__=='__main__':
    if sys.argv[1]=='merge':merge()
    else:
        w=int(sys.argv[1])
        records=[]
        for n in [200,2000,20000,200000,2000000,20000000]:
            records.extend(grid(n,w,65536))
            print(n,w,'ok',len(records))
        io.write(f'rounds/synthetic_{w}.csv',records)

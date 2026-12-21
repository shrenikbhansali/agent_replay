"""Finite risks for audits with a hard cap on the *total* number of calls.

Count-space variances, divided by n^2 when writing results. p2 below is
the probability that two different Y errors are both regressions. The
calculation averages over the distribution created by the design at a
fixed population, never over a model of prompts or private outcomes.
"""
from sent import *
import stats_io as io
from scipy.stats import hypergeom
import math

FRACTIONS=(.50,.65,.75,.80,.85,.90,.925,.95,.975,.99)
BASE=['adaptive','plug','sigma','q99','qn']
GRID=[0,2,10]


def srs(n,t,b):
    """Variance of the estimated count n*T_sample/b."""
    return (n-b)/(np.asarray(b)*(n-1))*t*(n-t)


def nested(n,t,m,large,both,a):
    v=t*(n-t)
    residual=v-2*a*t*(n-m)+a*a*m*(n-m)
    return ((n-large)*v/large+(n/both-n/large)*residual)/(n-1)


def best_nested(n,t,m,B):
    """Oracle coefficients and integer sizes for simple nested sampling."""
    both=np.arange(max(1,B),(n+B)//2+1)
    large=n+B-both
    a=t/m if m else 0.
    v=nested(n,t,m,large,both,a)
    j=v.argmin()
    return max(v[j],0.),int(large[j]),int(both[j]),a


def best_static(n,t,m,old_m,B):
    """Integer design oracle for every fixed labeling pattern.

    Model predictions are costs in {X only, Y only, pair, none}. Uniformly
    randomize the pattern over indices. Centered functions of one binary
    answer are scalar multiples of its bit. Thus a design-unbiased linear
    score on the four strata has the form in 'given', up to constants.
    True covariances are used only in this comparator.
    """
    x,y=t*0.+old_m/n,m/n
    tau=t/n
    v=tau*(1-tau)
    S=np.array([[x*(1-x),y-tau-x*y],[y-tau-x*y,y*(1-y)]])
    r=np.array([-x*tau,(1-y)*tau])
    a,b=S[0,0],S[1,1]
    d=S[1,0]
    def given(both,one_x):
        c=both/n
        px=one_x/n
        py=min(n-both,n+B-2*both)/n-px
        # Diagonalize the support when either marginal is deterministic.
        ax=0. if px<=0 or a<=0 else px/((px+c)*a)
        ay=0. if py<=0 or b<=0 else py/((py+c)*b)
        coeff=np.array([ax*(r[0]-d*ay*r[1]),ay*(r[1]-d*ax*r[0])])/(1-d*d*ax*ay)
        val=(v-coeff@r)/c-v
        return (max(0.,val*n*n/(n-1)),int(both),int(one_x),int(round(py*n)),*coeff.tolist())
    # Convex in real counts by the quadratic perspective. Binary search
    # on the inner integer allocation. For the outer design, continuous
    # inner minimum lower bounds the rounded one.
    def inner(both):
        width=min(n-both,n+B-2*both)
        if width==0:return given(both,0)
        lo,hi=0,width
        while lo<hi:
            j=(lo+hi)//2
            if given(both,j)[0]<=given(both,j+1)[0]:hi=j
            else:lo=j+1
        return given(both,lo)
    def relaxed(both):
        # At fixed pair allocation c and combined single amount w, the
        # best split of singles is proportional to |beta_i| sigma_i.
        width=min(n-both,n+B-2*both)
        if width==0 or min(a,b)<=0:return inner(both)[0]
        val=min(given(both,0)[0],given(both,width)[0])
        for sign in [1,-1]:
            s=np.array([np.sqrt(a),sign*np.sqrt(b)])
            G=S+both/width*np.outer(s,s)
            if np.linalg.det(G)<=1.e-30:continue
            coeff=np.linalg.solve(G,r)
            if sign*coeff[0]*coeff[1]>=0:
                val=min(val,((v-coeff@r)*n/both-v)*n*n/(n-1))
        return max(0.,val)
    # The minimum never needs fewer than B pairs: one can cover all cases
    # then upgrade singleton cases until exhausting the budget.
    lo,hi=max(1,B),(n+B)//2
    while lo<hi:
        mid=(lo+hi)//2
        if relaxed(mid)<=relaxed(mid+1):hi=mid
        else:lo=mid+1
    j=lo
    result=inner(j)
    for direction in [1,-1]:
        k=j+direction
        while max(1,B)<=k<=(n+B)//2 and relaxed(k)<result[0]-1.e-10:
            result=min(result,inner(k))
            k+=direction
    return result


def probs(m,t):
    p=t/m if m else 0.
    return p,p*(t-1)/(m-1) if m>1 else 0.


def fixed_screen(n,t,m,B,h):
    """Obtain Y on n-h cases, then X on up to h+B observed Y errors."""
    h=np.asarray(h,dtype=int)
    s=n-h
    d=h+B
    if np.any(d<=0) or np.any(s<=0):raise ValueError
    # Conditional on the number V of observed Y errors the selected X
    # cases form a uniform sample of the m Y errors.
    first=srs(n,t,s)
    if m<=1:return first
    mask=np.minimum(m,s)>d
    z=np.zeros_like(s,dtype=float)
    if np.any(mask):
        q=s[mask].astype(float);c=d[mask].astype(float)
        # E[V(V-c)_+]=E[V(V-1)1(V>c)]-(c-1)E[V1(V>c)].
        a=m*(m-1)*q*(q-1)/(n*(n-1))*hypergeom.sf(c-2,n-2,m-2,q-2)
        b=m*q/n*(c-1)*hypergeom.sf(c-1,n-1,m-1,q-1)
        z[mask]=np.maximum(0.,a-b)/c
    return first+(n/s)**2*t*(m-t)/(m*(m-1))*z



def screen_search(n,t,m,B):
    """Search all integer h after safe lower-bound pruning.

    The loss when the number V of screened errors exceeds capacity d=B+h
    uses E[V(V-d)_+], which is at least (E[V^2]-d E[V])_+. Use this
    bound at every h, evaluate the best relaxed choice, then evaluate
    exactly all remaining candidates that can possibly improve it.
    """
    cap=max(int(B==0),min(max(0,m-B),n-1))
    hs=np.arange(int(B==0),cap+1)
    q=n-hs.astype(float)
    d=B+hs
    mu=m*q/n
    variance=mu*(1-m/n)*hs/(n-1)
    v=t*(m-t)/max(1,m*(m-1))
    lo=srs(n,t,q)+(n/q)**2*v*np.maximum(0.,variance+mu*(mu-d))/d
    h=hs[lo.argmin()]
    upper=fixed_screen(n,t,m,B,h)
    assert np.min(lo)<=upper+1.e-6
    eligible=hs[lo<=upper+1.e-6]
    exact=fixed_screen(n,t,m,B,eligible)
    ix=exact.argmin()
    return int(eligible[ix]),float(exact[ix])


def upper_counts(n,n0,observed,delta):
    """One-sided 1-delta hypergeometric upper endpoint for m."""
    values,inv=np.unique(observed,return_inverse=True)
    lo=values.copy();hi=values+n-n0
    for _ in range(n.bit_length()+1):
        mid=(lo+hi+1)//2
        above=hypergeom.cdf(values,n,mid,n0)>=delta
        lo=np.where(above,mid,lo)
        hi=np.where(above,hi,mid-1)
        if np.all(lo==hi):break
    assert np.all(hi==lo)
    return lo[inv]


def simpler(n,n0,c0,B,name):
    if name in ('plug','sigma'):
        q=n*c0/n0
        if name=='sigma':q+=2*np.sqrt((c0+1.)*n*(n-n0))/n0
        planned=np.ceil(q).astype(int)
    elif name in ('q99','qn'):
        planned=upper_counts(n,n0,c0,.01 if name=='q99' else .5/n)
    else:raise ValueError
    return np.clip(planned-B,int(B==0),n-n0-1)


def conditional(m,t,B,L,c,h,observed_suffix):
    """Exact initial risk given prefix error counts and expected review
    variance given the counts through the suffix. No T composition observed.
    """
    p,p2=probs(m,t)
    q=m-c
    s=L-h
    first=(h/s)*(q*p-q*(q-1.)*p2/np.maximum(L-1,1))
    v=observed_suffix
    M=c+v
    sample=np.minimum(M,h+B)
    factor=L/s
    # E design variance of a total using a uniform sample among M residuals.
    # The two weights 1 and L/s are known before X is seen.
    second=np.maximum(0.,(M-sample)/np.maximum(sample,1))*(
            (p-p2)*(c+v*factor**2)+p2*c.astype(float)*v*(factor-1)**2/np.maximum(M-1,1))
    return first,second,sample


def hyper(rng,total,err,size):
    # Supports zero samples and censuses even on older NumPy versions.
    valid=(size>0)&(size<total)&(err>0)&(err<total)
    z=np.where(size==total,err,np.where(err==total,size,0))
    total,err,size=np.broadcast_arrays(total,err,size)
    if np.any(valid):
        z[valid]=rng.hypergeometric(err[valid],(total-err)[valid],size[valid])
    return z.astype(np.int64)


def audit_draws(n,t,m,B,reps,seed):
    """Simulate Y counts only. Integrate out all X grades and review draws."""
    rng=np.random.default_rng(seed)
    n0=n//4
    c0=rng.hypergeometric(m,n-m,n0,size=reps)
    out={}
    lengths=decision1(n,c0)
    cp=c0+hyper(rng,n-n0,m-c0,n-n0-lengths)
    for name in BASE:
        if name=='adaptive':
            L,c=lengths,cp
            h=decision2(n,L,c,B)
        else:
            L,c=n-n0,c0
            h=simpler(n,n0,c0,B,name)
        v=hyper(rng,L,m-c,L-h)
        first,second,sample=conditional(m,t,B,L,c,h,v)
        total=first+second
        assert (sample<=h+B).all() and np.all((h>=0)&(h<L)) and first.min()>=-1e-10
        out[name]=total,dict(first=first.mean(),second=second.mean(),
                      skipped=h.mean(),sample=sample.mean(),screened=n-h.mean(),
                      overflow=(c+v>sample).mean(),reserve=B+h.mean()-sample.mean(),
                      p_skip_extension=(np.asarray(L)==n-n0).mean())
    return out


def analyze(counts,percent,reps,seed,identity):
    a,t,u,d=map(int,counts)
    n=a+t+u+d;m=t+d;B=int(n*percent//100);cap=n+B
    common=dict(**identity,percent=percent,n=n,t=t,m=m,old=u+d,B=B,seed=seed)
    out=[]
    def add(name,V,mc=0.,samples=0,**kw):
        assert V>=-1.e-8 and np.isfinite(V),(V,common)
        rmse=math.sqrt(max(0.,V))/n
        out.append(dict(**common,method=name,rmse=rmse,mse=V/n**2,mse_se=mc/n**2,
            reps=samples,**kw))
    both=cap//2
    add('pair',srs(n,t,both),screened=both,sample=both)
    z=(math.sqrt(3)-1)/2
    # Allocate surplus by keeping the same proportion, respecting both counts.
    b=max(B,int(z*n)) if B==0 else max(B,int(z*cap))
    q=min(n,int((1-z)*cap))
    assert b+q<=cap and b<=q
    add('difference',nested(n,t,m,q,b,.75),screened=q,sample=b,coef=.75)
    V,q,b,z=best_nested(n,t,m,B)
    add('oracle_nested',V,screened=q,sample=b,coef=z)
    v,b,x,y,cx,cy=best_static(n,t,m,u+d,B)
    assert v<=V+1.e-5,(common,v,V)
    add('oracle_static',v,screened=b+y,sample=b+x,coef=cy,coef_x=cx,paired=b)
    for f in FRACTIONS:
        h=n-int(np.rint(n*f))
        add('screen_'+str(f),float(fixed_screen(n,t,m,B,h)),screened=n-h,skipped=h)
    h=max(0,m-B) if m<n else n-1
    if not h+B:h=1
    add('oracle_cap',float(fixed_screen(n,t,m,B,h)),screened=n-h,skipped=h)
    hs=np.arange(int(B==0),h+1)
    V=fixed_screen(n,t,m,B,hs)
    h=int(hs[V.argmin()])
    add('oracle_screen',V,screened=n-h,skipped=h)
    a1=audit_draws(n,t,m,B,reps,seed)
    for name,(risk,cost) in a1.items():
        diff=risk-a1['adaptive'][0]
        add(name,risk.mean(),risk.std(ddof=1)/np.sqrt(reps),reps,
            paired=diff.mean()/n**2,paired_se=diff.std(ddof=1)/np.sqrt(reps)/n**2,**cost)
    return out


def cases(dataset):
    if dataset=='new':
        valid=load(DEST/'valid.json')
        assert valid['cases']==digest(io.RES/'sentiment/cases.csv')
        rows=io.csv_rows(io.RES/'sentiment/cases.csv')
    elif dataset=='transfer':
        rows=[dict(r,dataset=r['split']) for r in io.csv_rows(io.RES/'pros_realized.csv') if r['task']=='regression']
    elif dataset=='increment':
        rows=[dict(r,family=r['model']+'_'+r['seed'],dataset='_'.join((r['old'],r['branch'],r['mode'])))
              for r in io.csv_rows(io.RES/'increment/cases.csv')]
    else:raise ValueError
    assert len(rows)=={'new':9,'transfer':24,'increment':32}[dataset]
    return rows


def run(dataset,part,parts,reps=65536):
    start=datetime.now(timezone.utc)
    rows=cases(dataset);out=[]
    for i,row in enumerate(rows):
        if i%parts!=part:continue
        count=[int(row['n'+s]) for s in ('00','01','10','11')]
        assert sum(count)==int(row['n'])
        print(i,row['family'],row['dataset'],count)
        for swap in ([0,1] if dataset=='new' else [0]):
            c=count if not swap else [count[i] for i in (0,2,1,3)]
            for pc in GRID:
                identity=dict(study=dataset,family=row['family'],dataset=row['dataset'],swap=swap)
                seed=[SEED+703,i,pc,swap,dict(new=0,transfer=1,increment=2)[dataset]]
                out+=analyze(c,pc,reps,seed,identity)
                print('done',i,swap,pc,round((datetime.now(timezone.utc)-start).total_seconds(),3))
    io.write(f'sentiment/replay_{dataset}_{part}.csv',out)


if __name__=='__main__':
    import sys
    run(sys.argv[1],*map(int,sys.argv[2:]))

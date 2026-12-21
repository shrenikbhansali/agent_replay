"""Validation of finite risk integrals with direct randomized evaluations.

Use only on the complete answer tables. Each simulated call here reads a
fixed response. No added expense of model inference is implied.
"""
import sys,math
import numpy as np
import quota
import dense
import sent
import stats_io as io
import sent_risk as risk


class Fixed:
    def __init__(self,z):self.z=z
    def permutation(self,n):return self.z


def original(y,x,order,rng,B=0):
    n=len(y)
    Y=y[order]
    y0=n//4
    c=int(Y[:y0].sum())
    L=int(sent.decision1(n,c))
    p=n-L
    c=int(Y[:p].sum())
    h=int(sent.decision2(n,L,c,B))
    a=np.flatnonzero(Y[:n-h])
    w=rng.choice(a,min(len(a),h+B),replace=False)
    assert n-h+len(w)<=n+B
    val=sent.estimate(n,L,h,len(a),x[order[w]],w>=p)
    return val,n-h+len(w)


def test(row,data,reps,tiers,index):
    n=int(row['n'])
    fam=row['family'];ds=row['dataset']
    j=list(sent.SPLITS).index(ds)
    order,first_rng=sent.indices(fam,j)
    old,new=sent.FAMILIES[fam]
    x,y=(data[f][sent.section(j)] for f in (old,new))
    order=order-sent.section(j).start
    val,cost=original(y,x,order,first_rng)
    assert abs(val-float(row['estimate']))<1e-14 and cost==int(row['total'])
    t=int(row['n01']);m=t+int(row['n11']);mu=t/n
    assert int(((x==0)&(y==1)).sum())==t and int(y.sum())==m
    results=[];intervals=[]
    pos=lambda ix:y[ix]
    neg=lambda ix:x[ix]
    for pc in tiers:
        B=n*pc//100;budget=n+B
        rng=np.random.default_rng([68952,index,pc])
        methods=['adaptive','pathak','kremers','uncorrected','pair']
        theory={kind:quota.law(n,m,t,budget,kind)['mse'] for kind in methods[1:-1]}
        theory['pair']=risk.srs(n,t,budget//2)/n**2
        if pc==0:
            for block in (True,False):
                tag='dense' if block else 'dense_static'
                ny,nx,u=dense.sizes(n,budget,1,.1,block)
                theory[tag]=float(dense.screen(n,t,m,ny,nx) if block else risk.nested(n,t,m,ny,nx,u)/n**2)
                methods.append(tag)
        vals=np.empty((reps,len(methods)))
        for k in range(reps):
            perm=rng.permutation(n)
            f=Fixed(perm)
            vals[k,0]=original(y,x,perm,rng,B)[0]
            q=quota.audit(n,budget,pos,neg,f)
            vals[k,1]=q.estimate
            # Compute Kremers' alternative directly from the crossing item.
            Y=y[perm]
            T=(x[perm]==0)&(Y==1)
            cum=Y.cumsum()+np.arange(1,n+1)
            stop=min(n,int(np.searchsorted(cum,budget-1))+1)
            hit=int(T[:stop].sum())
            side=int(Y[:stop].sum())
            vals[k,3]=hit/stop
            vals[k,2]=hit*(side-1)/(side*(stop-1)) if cum[stop-1]==budget else hit/stop
            num=budget//2
            count=int(T[:num].sum())
            vals[k,4]=count/num
            if pc==0:
                vals[k,5]=dense.audit(n,budget,pos,[neg],f,cap=.1).estimates[0]
                vals[k,6]=dense.audit(n,budget,pos,[neg],f,cap=.1,adaptive=False).estimates[0]
            if k<64 and pc==0:
                lo,hi,l,h=quota.interval(n,budget,q.certified,q.observed_x,q.found)
                a=quota.invert(n,num,count,.025,True)
                b=quota.invert(n,num,count,.025,False)
                intervals.append(dict(family=fam,dataset=ds,n=n,t=t,m=m,rep=k,lo=lo,hi=hi,lower_m=l,upper_m=h,
                                covers=int(lo<=t<=hi and l<=m<=h),width=(hi-lo)/n,pair_lo=a,pair_hi=b,
                                pair_covers=int(a<=t<=b),pair_width=(b-a)/n))
        err=vals-mu
        for j,method in enumerate(methods):
            z=err[:,j]
            diff=z*z-err[:,1]**2
            results.append(dict(family=fam,dataset=ds,n=n,t=t,m=m,percent=pc,method=method,samples=reps,
                         bias=z.mean(),bias_se=z.std(ddof=1)/np.sqrt(reps),mse=(z**2).mean(),mse_se=(z**2).std(ddof=1)/np.sqrt(reps),
                         paired=diff.mean(),paired_se=diff.std(ddof=1)/np.sqrt(reps),theory=theory.get(method,'')))
        print(fam,ds,pc,'max z',max(abs((v['mse']-v['theory'])/v['mse_se']) for v in results if v['theory'] and v['mse_se']))
    return results,intervals


def main(part,parts):
    rows=risk.cases('new')
    info=sent.load(sent.DEST/'valid.json')
    bits=sent.restore(sent.DEST/'paired.npz',info['file'])
    output=[];bounds=[]
    for i,row in enumerate(rows):
        if i%parts!=part:continue
        v,w=test(row,bits,4096,[0,2,10] if i in (0,4,8) else [0],i)
        output+=v;bounds+=w
    io.write(f'sentiment/literal_{part}.csv',output)
    io.write(f'sentiment/bounds_{part}.csv',bounds)


if __name__=='__main__':main(*map(int,sys.argv[1:]))

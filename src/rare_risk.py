"""Exact audit variances over simulated first assignments for a fixed released binary table."""
import argparse
from stats_io import *
import rare
import wmt_data as wd
import rubric_data as rd
import judgment_data as jd
from human import rubric_pair
from minimax import pair_projection
from finite import population_rate

OBJ=('regression','improvement','change','net')
SCORE=np.array([[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,1.,1.,0.],[0.,1.,-1.,0.]]).T
END=np.array([[0,1],[2,3],[0,2],[1,3]])


def get_cases(dataset):
    if dataset=='wmt':
        for split in wd.SPLITS:
            rows=wd.load_inputs(split)
            y=wd.labels(split)['y'][:,0]
            for u,v in wd.PAIRS[split[:2]]:
                i,j,_=wd.pair_idx(rows,u,v)
                yield dict(dataset=dataset,split=split,change=u+'-to-'+v),np.stack([y[i],y[j]],1)
        return
    for split in ('development','validation'):
        if dataset=='rubric':
            y=rd.labels(split)['y']
            for change in ('criterion','quality_length'):
                yield dict(dataset=dataset,split=split,change=change),rubric_pair(y,change)
        elif dataset=='judgment':
            y=jd.labels(split)['pair']
            yield dict(dataset=dataset,split=split,change='strong_second'),(y==2).astype(int)
        else:raise ValueError(dataset)


def split_tables(count,reps,rng):
    """Uniform random partition and independent random sides summarized by cell counts."""
    n=sum(count)
    a=rng.multivariate_hypergeometric(count,(n+1)//2,size=reps)
    f=np.stack((a,count-a),axis=1)
    x=rng.binomial(f,.5)
    return np.stack((x,f-x),axis=2)


def symbols(table):
    x,y=table[:,0],table[:,1]
    return np.concatenate([x.reshape(-1,2,2),y.reshape(-1,2,2).transpose(0,2,1)],axis=1)


def var_simple(n,counts):
    # sample variance using finite denominator n-1, for all four objectives
    return ((counts@(SCORE**2))-(counts@SCORE)**2/n)/max(1,n-1)


def orientation_eval(table,ell):
    """Return conditional mean and the coefficient of (1/b−1/M)_+ for each first partition."""
    rep=len(table)
    ids=np.arange(rep)
    counts=table.sum(1)
    n=counts.sum(1)
    assert (n==n[0]).all()
    n=int(n[0])
    g,eta=rare.formulas(SCORE)
    tab=symbols(table)
    obs=tab.sum(-1)
    opposite=1-ell//2
    r=tab[ids,ell]
    u=obs[ids,(2*opposite)];v=obs[ids,(2*opposite+1)]
    K=n-u-v
    M=r.sum(-1)
    edge=(K==n)|(K==0)
    val=((u[:,None]*g[ell,0]+v[:,None]*g[ell,1])/(n-K).clip(1)[:,None]+
         np.einsum('ri,rik->rk',r,eta[ell])/K.clip(1)[:,None])
    sq=((M/K.clip(1))**2*r[:,0]*r[:,1]/(M*np.maximum(M-1,1)).clip(1))[:,None]*(eta[ell,0]-eta[ell,1])**2
    if edge.any():
        val[edge]=counts[edge]@SCORE/n
        sq[edge]=var_simple(n,counts[edge])
        M[edge]=n
    return n,val,sq,M


def ambiguity(table):
    """Eligibility sampling per objective. Midpoint is known from the first log."""
    n=table[0].sum()
    tab=symbols(table)
    f=SCORE[END]
    width=np.ptp(f,axis=1)
    r=f-f.mean(axis=1,keepdims=True)
    m=tab.sum(2)@(width>0).astype(int)
    s=np.einsum('rti,tik->rk',tab,r)
    ss=np.einsum('rti,tik->rk',tab,r*r)
    coef=(m/n)**2*((ss-s*s/np.maximum(1,m))/np.maximum(1,m-1)).clip(0.)
    return m,coef


def pack(key,name,b,err,var,used):
    mse=err*err+var
    reps=len(mse)
    mc_se=mse.std(0,ddof=1)/np.sqrt(reps) if reps>1 else np.zeros(len(OBJ))
    se=err.std(0,ddof=1)/np.sqrt(reps) if reps>1 else np.zeros(len(OBJ))
    rmse=np.sqrt(mse.mean(0))
    cost=np.broadcast_to(np.asarray(used),mse.shape)
    for j,obj in enumerate(OBJ):
        yield dict(**key,task=obj,method=name,B=b,rmse=rmse[j],mc_se=mc_se[j]/max(2*rmse[j],1e-25),
            mse_se=mc_se[j],mean_error=err[:,j].mean(),mean_error_se=se[j],mean_spent=cost[:,j].mean(),
            first_rms=np.sqrt(np.mean(err[:,j]**2)),second_rms=np.sqrt(np.mean(var[:,j])),
            min_spent=cost[:,j].min(),max_spent=cost[:,j].max(),reps=reps)


def benchmark(key,pair,reps,seed):
    counts=np.bincount(2*pair[:,0]+pair[:,1],minlength=4)
    N=len(pair)
    n=N
    target=counts@SCORE/n
    orient=counts[END].sum(1)
    r=int(np.argmin(orient))
    p=orient.min()/N
    mgen=np.sqrt(counts[END].prod(1).min())/N
    meta=dict(**key,n=n,**dict(zip(('n00','n01','n10','n11'),counts)),r=p,G=mgen,C_local=p/2,
              hindsight_orientation=r,seed=seed)
    rng=np.random.default_rng(seed)
    tables=split_tables(counts,reps,rng)
    full=tables.sum(1)
    selected=[rare.rarest(symbols(tables[:,j]).sum(-1)) for j in (1,0)]
    meta.update(**{f'prob_{v}':np.mean(np.array(selected)==v) for v in range(4)})
    pp=[]
    for j in range(4):
        f=SCORE[:,j]
        z=pair_projection(np.ones((2,2),bool),f.reshape(2,2),True)
        v=z.channel.T@(z.h*z.h)-(z.channel.T@z.h)**2
        first=(counts@v)/N
        res=z.residual
        var=(counts@(res*res)-(counts@res)**2/N)/(N-1)
        pp.append([first,counts@res/n,var])
    first,mean,s2=np.array(pp).T
    budgets=sorted(set([2,4,8,16,32,64,128,int(.02*n),int(.1*n)]))
    budgets=[b for b in budgets if 2<=b<=n]
    M,vc=ambiguity(full)
    for B in budgets:
        # An eligibility sampler consumes the budget separately for each score.
        v=vc*(1/B-1/np.maximum(M,1)).clip(0.)
        yield from pack(meta,'ambiguity_individual',B,np.zeros_like(v),v,np.minimum(B,M))
        v=var_simple(n,counts)*(1/B-1/n)
        yield from pack(meta,'srs',B,np.zeros((1,4)),v[None],B)
        for name,shrink in [('cycle',0.),('cycle_shrink',population_rate(n,B))]:
            err=(-shrink*mean)[None]
            v=(1-B/n)*first/n+(1-shrink)**2*s2*(1/B-1/n)
            yield from pack(meta,name,B,err,v[None],B)
    for ell in range(6):
        if ell==4:
            folds=[orientation_eval(tables[:,j],selected[j]) for j in (0,1)]
            name='cross_rare'
        elif ell==5:
            # Shown only to diagnose selection bias of the unsplit plug-in.
            folds=[orientation_eval(full,rare.rarest(symbols(full).sum(-1)))]
            name='reuse_biased'
        else:
            folds=[orientation_eval(full,np.full(reps,ell,dtype=int))]
            name='fixed_'+str(ell)
        err=sum((K/n)*val for K,val,coef,m in folds)-target
        for B in budgets:
            share=[B] if len(folds)==1 else [(B+1)//2,B//2]
            v=sum((K/n)**2*coef*(1/b-1/np.maximum(1,m)).clip(0.)[:,None]
                  for b,(K,val,coef,m) in zip(share,folds))
            used=sum(np.minimum(b,m) for b,(K,val,coef,m) in zip(share,folds))
            assert np.max(used)<=B
            yield from pack(meta,name,B,err,v,used[:,None])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('--reps',type=int,default=65536)
    a=ap.parse_args()
    output=[]
    for i,(key,pair) in enumerate(get_cases(a.dataset)):
        sub=list(benchmark(key,pair,a.reps,920071+817*i))
        output.extend(sub)
        print(key,len(pair))
        for z in sub:
            if z['task']=='regression' and z['B']==int(.02*len(pair)):
                print(z['method'],*[round(z[k]*100,4) for k in ('rmse','mc_se','mean_error','mean_error_se')],round(z['mean_spent'],2))
    write('rare_'+a.dataset+'.csv',output)


if __name__=='__main__':main()

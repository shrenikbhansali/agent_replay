"""Post-commitment checks and fixed-population risk calculations for 82.

MSE is in squared proportions, pp denotes percentage points. The unit of
the pooled comparison is a task, with a maximum over the two predecessors.
Reruns on the same population do not increase the number of tasks.
"""
from wili import *
import sys,math,time
import stats_io as io
import panel_risk as pr
import dense
import batches
import batch_moments as bm
import sent


def observed():
    valid=load(BASE/'valid.json')
    assert valid['commit']==digest(ref(5))
    for f in ('cases','compute'):
        assert digest(io.RES/f'wili/{f}.csv')==valid[f]
    rows=io.csv_rows(io.RES/'wili/cases.csv')
    a=restore(BASE/'full.npz',valid['file'])
    assert np.isin(a['bits'],[0,1]).all()
    for t,r in enumerate(rows):
        n,m,counts,ts,us,gram=pr.from_record(r)
        y,u,v=a['bits'][:,table(t)]
        np.testing.assert_array_equal(counts,np.bincount(y+4*u+2*v,minlength=8))
        assert N==n and TASKS[t]==r['dataset']
    prices=[('measured',valid['prices']),('unit',[1,1,1]),('size',[1,7,13])]
    return rows,a['bits'],prices


def descriptor(t,kind,w):
    return dict(task=t,dataset=TASKS[t],tariff=kind,w1=w[1],w2=w[2])


def oracle():
    """Fractional hindsight upper/lower bounds for nonadaptive mask rules."""
    import profile_oracle as opt
    data,_,rates=observed()
    records=[];prices=[]
    for t,r in enumerate(data):
        table=pr.from_record(r)[2]
        for name,w in rates:
            keys=descriptor(t,name,w)
            charge=[1,w[2],w[1]]
            s=opt.solve([table],opt.scores(3,'T'),charge)
            v,=s['panels']
            print(name,t,w,s['status'],s['gap'],100*math.sqrt(s['upper']))
            records.append(dict(**keys,W=sum(w[1:]),lower=s['lower'],upper=s['upper'],relative=s['gap'],
               pp=100*math.sqrt(s['upper']),bound_pp=100*math.sqrt(s['lower']),status=s['status'],cost=v['spent'],
               T1=v['mse'][0],T2=v['mse'][1],**{f'mask_{j:03b}':int(x) for j,x in enumerate(v['design'],1)}))
    io.write('wili/oracle.csv',records)


def earlier(rng,n,m,t,W,reps):
    """64 weighted extrapolation. Multiply both original untruncated reservations by W."""
    p=n//4
    u=bm.hg(rng,n,m,p,reps)
    L=np.minimum(n-p,W*sent.decision1(n,u))
    c=u+bm.hg(rng,n-p,m-u,n-p-L)
    h=np.minimum(L-1,W*sent.decision2(n,L,c))
    a=bm.hg(rng,L,m-c,L-h)
    j=np.minimum(h//W,c+a)
    assert np.all((h>=W)&(h<L))
    mse=bm.sparse_mse(m,t,L,h,c,a,j)/n**2
    return [dict(n=n,m=m,side=i+1,t=t[i],W=W,method='pilot64',samples=reps,
            cost=float((n-h+W*j).mean()),y=float(n-h.mean()),verified=j.mean(),share_partial=(j<c+a).mean(),
            mse=float(col.mean()),se=float(col.std(ddof=1)/math.sqrt(reps)),
            pp=100*math.sqrt(max(0.,col.mean()))) for i,col in enumerate(mse.T)]


def moments(task,reps=131072):
    import gc
    data,_,rates=observed()
    row=data[task]
    n,m,counts,t,us,gram=pr.from_record(row)
    cases=counts[[7,3,5,1]].tolist()
    records=[]
    for name,w in rates:
        W=sum(w[1:])
        seed=[SEED,4,task,W]
        prior=pr.controls(row,w,migration=True)
        r=float(batches.rate(m/n,np.asarray(t)/max(1,m),n,W))
        s=min(n-W,max(1,int(n/(1+W*m/n*r))))
        cap=(n-s)//W
        exact=[float(dense.screen(n,k,m,s,cap)) for k in t]
        prior.append(dict(method='oracle_rate',T1=exact[0],T2=exact[1],screen=s,capacity=cap,r=r))
        draws=bm.summarize(n,cases,W,reps,seed)
        draws+=earlier(np.random.default_rng([*seed,1]),n,m,t,W,reps)
        for v in prior:
            for i,k in enumerate(['T1','T2'],1):
                loss=v[k]
                extra={k:v[k] for k in ['cost','screen','capacity','r','accepted','verified','screened'] if k in v}
                draws.append(dict(side=i,method=v['method'],mse=loss,pp=100*math.sqrt(max(0.,loss)),
                             se=0.,n=n,m=m,W=W,t=t[i-1],**extra))
        for v in draws:
            v.setdefault('bias',0.);v.setdefault('bias_se',0.)
        assert len(draws)==len({(a['side'],a['method']) for a in draws})
        records.extend(dict(**descriptor(task,name,w),**item) for item in draws)
        print('conditional moments',name,task,n,m,t,'seed',seed,'repetitions',reps,len(draws))
        gc.collect()
    io.write(f'wili/moments_{task}.csv',records)


def waves(rng,m,W,reps,n=N):
    """Literal safe Y batches for the quota control. One terminal review wave."""
    total=np.full(reps,n)
    rem=np.full(reps,n)
    left=np.full(reps,m)
    steps=np.zeros(reps,int)
    calls=np.zeros(reps,int)
    reject=np.zeros(reps,int)
    while rem.max():
        k=np.minimum(total,np.maximum((rem>0).astype(int),rem//(W+1)))
        a=bm.hg(rng,total,left,k)
        overflow=(k+W*a>rem)
        assert np.all((k[overflow]==1)&(a[overflow]==1))
        # Mark the final overrun as excluded from the prefix. Cost of
        # probing its Y is still paid.
        steps+=k>0
        calls+=k+W*(a-overflow)
        reject+=overflow
        rem=np.maximum(0,rem-k-W*a)
        total-=k;left-=a
        assert steps.max()<n+1
    ycalls=n-total
    old=m-left-reject
    budget=ycalls+W*old
    assert np.array_equal(budget,calls) and rem.max()==0 and budget.max()<=n
    return dict(ywaves=steps.mean(),waves=(steps+(old>0)).mean(),p95=np.quantile(steps+(old>0),.95),
           screened=ycalls.mean(),checked=old.mean(),rejected=reject.mean(),cost=budget.mean(),
           y_se=ycalls.std(ddof=1)/np.sqrt(reps),old_se=old.std(ddof=1)/np.sqrt(reps))


def literal(reps=2048):
    """Independent checks using indices and binary grade callbacks."""
    import wili_paid
    data,bits,rates=observed()
    records=[];runtime=[]
    band=load(BASE/'bands.json')
    assert band['commit']==digest(ref(5)) and band['bands']==digest(io.RES/'wili/paid_intervals.csv')
    checks=[]
    for r in io.csv_rows(io.RES/'wili/paid_intervals.csv'):
        row=data[int(r['task'])]
        count=int(row['T'+r['side']]);m=int(row['m'])
        checks.append(dict(**r,actual=count,m=m,covered=int(int(r['lo'])<=count<=int(r['hi'])),
                  y_covered=int(int(r['lo_y'])<=m<=int(r['hi_y']))))
    io.write('wili/intervals.csv',checks)
    for t,row in enumerate(data):
        n,m,_,target,us,gram=pr.from_record(row)
        for name,w in rates:
            W=sum(w[1:])
            a=bits[:,table(t)]
            if name=='measured':
                est=load(ref(5))['est'][t]
                trace,mask=wili_paid.physical(a,t,w,est)
                assert int(mask.sum())==est['Y']+2*est['J']
            seed=[SEED,5,t,W]
            rng=np.random.default_rng(seed)
            y,x,z=a
            errors=[];paid=[];rnd=[];branch=[]
            timer=time.monotonic()
            for trial in range(reps):
                result=batches.audit(n,lambda i:y[i],[lambda i:x[i],lambda i:z[i]],rng,4,w[1:])
                assert result.cost<=n and result.rounds<=4
                errors.append((result.count-target)/n);paid.append(result.cost)
                rnd.append(result.rounds);branch.append(result.branch=='four-sparse')
            estimates=np.asarray(errors)
            for i in range(2):
                v=estimates[:,i]
                records.append(dict(**descriptor(t,name,w),W=W,n=n,m=m,t=target[i],side=i+1,
                    seed=str(seed),reps=reps,mean_cost=np.mean(paid),max_cost=max(paid),
                    waves=np.mean(rnd),sparse=np.mean(branch),bias=v.mean(),bias_se=v.std(ddof=1)/np.sqrt(reps),
                    mse=(v*v).mean(),se=(v*v).std(ddof=1)/np.sqrt(reps),pp=100*np.sqrt((v*v).mean())))
            v=waves(np.random.default_rng([*seed,1]),m,W,65536)
            exact=pr.quotas(n,m,gram,W)
            for key,old,se in [('screened','screened','y_se'),('checked','verified','old_se')]:
                diff=v[key]-exact[old]
                v[key+'_diff']=diff
                assert abs(diff)<=6*v[se]+1.e-7
            runtime.append(dict(**descriptor(t,name,w),W=W,reps=65536,**v))
            print('literal',t,name,round(time.monotonic()-timer,2),'sec',np.mean(paid),'quota waves',v['waves'])
    io.write('wili/literal.csv',records);io.write('wili/waves_quota.csv',runtime)


if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='oracle':oracle()
    elif arg=='literal':literal()
    else:moments(int(arg))

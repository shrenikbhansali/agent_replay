"""325. Empirical one-outcome verification risk on exact recovered trajectories. No training or test queries."""
from editbudget import design,optimal,columns,contrasts,combine,norms,envelope,draw
from interaction import canonical,BITS,MIX
from factor307 import read as readcsv,write,D,ROOT
from shop_world import OUT,HOME,read,sha
import itertools,sys,numpy as np,time,math
from collections import defaultdict

def bytesig(v):return tuple(map(tuple,v[0])),None if v[1]is None else tuple(map(tuple,v[1]))
def planning(m,area,s):
    log=D/f'actions324_{m}_{area}_U{s}.txt'
    p=log.with_suffix('.json');a=read(log)
    file=D/f'exact312_{m}_{area}_U{s}_cases.csv'
    assert a['actions']==sha(p)and a['answers']==sha(file)
    T=read(p);Z=[v for v in readcsv(file)if v['calibration']=='main']
    assert list(T)==[r['uid']for r in Z]
    X=[];Y=[];K=[]
    for r in Z:
        acts=T[r['uid']]
        f=[bytesig(v)if v[1]is not None else None for v in acts]
        idx=canonical(f)
        expected=np.array([int(r['s'+''.join(map(str,b))])for b in BITS])
        y=np.zeros(8);known=np.zeros(8,bool)
        for a,i,z in zip(f,idx,expected):
            y[i]=z;known[i]=a is None
        assert np.array_equal(y[list(idx)],expected)and sum(y)<=1 and y[known].sum()==0
        X.append(idx);Y.append(y);K.append(known)
    return np.array(X),np.array(Y),np.array(K)
def commerce(jobs):
    from inspect_summary import references,check,policy,stem,cases,reports,locate,tag,lists
    ref,obs,order=references()
    Y=obs['success'].astype(int)
    match=read(HOME/'families309.json')
    assert match['streams']==sha(lists())
    own=np.array([match['pool'][u]=='A'for u,g,i in ref])
    versions=defaultdict(dict)
    for job in jobs:
        cfg=read(locate(job)/'args.json')
        r=reports(job)
        z=read(cases(stem(job),'policy'));p=OUT/(stem(job)+'_policy.npz')
        assert sha(p)==z['npz']and set(z['issued'])==set(r)
        with np.load(p,allow_pickle=False)as data:
            parts=np.stack([data['pred_neural'][:,1],*data['1_transfer_votes']])
            a,_,ch=check(obs,ref,order,policy(job,'transfer','four'))
            assert np.array_equal(np.argmax(parts.sum(0),axis=1),ch)
            name=cfg['size']+'x'+str(4*cfg['steps'])
            versions[name][cfg['pool']]=parts
    out=dict(origin=np.zeros_like(parts))
    for k,t in versions.items():out[k]=np.where(own[None,:,None],t['B'],t['A'])
    for l,h in itertools.combinations(out,2):
        if l!='origin' and l[0]!=h[0]and l[1:]!=h[1:]:continue
        W=out[l],out[h]
        X=np.stack([np.argmax(sum(W[j][i]for i,j in enumerate(bit)),axis=1)for bit in BITS],axis=1)
        yield l+'_to_'+h,(X,Y,np.zeros_like(Y,dtype=bool))
def allocation(X,C,which,budget):
    s=np.linalg.norm(C,axis=2)
    el=s.sum(1)>0
    if not np.any(el):return s
    z=np.eye(s.shape[1])[X].mean(1)
    if which=='design':return design(s,s.sum(1),budget)
    if which=='uniform':return design(z,np.ones(len(s)),budget)
    if which=='distinct':return design((z>0).astype(float),((z>0).sum(1)>1).astype(float),budget)
    if which=='gini':return design((z>0).astype(float),np.maximum(0.,1.-(z*z).sum(1)),budget)
    if which=='support':return design((s>0).astype(float),el.astype(float),budget)
    if which=='local':return design(s,el.astype(float),budget)
    raise ValueError(which)
def variance(parts,w):
    """Exact trace covariance of the HT sum over selected rows via recursive conditional variance."""
    h=np.minimum(parts,1.)
    d=combine(h);v=w.copy();ans=0.
    t=d.h.copy()
    for L in d.depths:
        u,j,flag=d.pairs[L].T
        q=d.probs[L,None]
        a=v[u];b=v[j]
        z=t[u]+t[j]-flag
        d2=((a-b)**2).sum(1)
        factor=np.where(flag,1.-z,z)
        ans+=np.sum(factor*q[:,0]*(1.-q[:,0])*d2)
        # For a high-mass join the fractional slot adds an answer only when both are included.
        v[u]=np.where(flag[:,None],(1.-q)*a+q*b,q*a+(1.-q)*b)
        t[u]=z
    return float(ans)
def conditional_risk(X,Y,c,p,q,mc=0):
    s=np.linalg.norm(c,axis=2)
    assert np.all((s==0.)|(p>0.))
    u=np.where(p>0.,p,1.)
    capacity=np.sum(s*s/u)*.25
    h=p.sum(1);den=np.where(h>0.,h,1.)
    G=np.einsum('ia,iaj->ij',Y-.5,c)
    within=capacity-np.sum(G*G/den[:,None])
    between=variance(h,G/den[:,None])
    actual=within+between
    assert -1.e-9<=actual<=capacity+1.e-9 and within>=-1.e-9
    assert abs(h.sum()-round(h.sum()))<1.e-8
    out=dict(n=len(h),cost=round(h.sum()),risk=actual,bound=capacity,within=within,between=between,
       rmse=np.sqrt(max(actual,0.))*100.,maxrmse=np.sqrt(capacity)*100.,sim=0.,mcse=0.,trials=mc)
    if mc:
        vals=[];tic=time.monotonic()
        for n in range(mc//500):
            a=draw(p,q,500)
            j,i=np.where(a>=0);t=a[j,i]
            # Only selected labels enter the estimate.
            v=((Y[i,t]-.5)/p[i,t])[:,None]*c[i,t]
            H=v.reshape(500,round(h.sum()),c.shape[2]).sum(1)
            vals.append(((H-G.sum(0))**2).sum(1))
        vals=np.concatenate(vals)
        out.update(sim=vals.mean(),mcse=vals.std()/np.sqrt(len(vals)))
        assert abs(out['sim']-actual)<6.*out['mcse']+1.e-12
    return out
def measure(name,seed,X,Y,known,mc):
    n=len(X);ans=[]
    for which in ['mixed','joint']:
        c=columns(X,contrasts(3,which),Y.shape[1])/n
        assert np.allclose(c.sum(1),0.)
        for mode in ['all','public']if known.any()else ['all']:
            z=c if mode=='all'else c*(~known)[:,:,None]
            for frac in [64,16,4,2]:
                b=n//frac;worst=None
                for arm in ['design','support','distinct','gini','local','uniform']:
                    p=allocation(X,z,arm,b)
                    test=mc and frac==16 and which=='mixed'and mode=='all'
                    row=conditional_risk(X,Y,z,p,np.random.default_rng(325),mc if test else 0)
                    worst=row['bound']if worst is None else worst
                    assert row['bound']>=worst-1.e-11,(name,seed,arm,worst,row)
                    ans.append(dict(task=name,seed=seed,coeff=which,mode=mode,fraction=frac,policy=arm,**row))
    print('measured',name,seed,len(ans),sum(row['trials']for row in ans),flush=True)
    return ans
def report(kind,r):
    fn=ROOT/'results'/'skills'/('budget325_'+kind)
    by=defaultdict(list)
    for e in r:by[tuple(e[k]for k in ('task','coeff','mode','fraction','policy'))].append(e)
    out=[]
    for (task,coef,mode,frac,arm),z in by.items():
        cost,risk,bound=np.mean([[e[k]for k in ('cost','risk','bound')]for e in z],axis=0)
        out.append(dict(task=task,coeff=coef,mode=mode,fraction=frac,policy=arm,
                starts=len(z),n=z[0]['n'],b=z[0]['n']//frac,cost=cost,risk=risk,worst=bound,
                rmse=100.*np.sqrt(max(0.,risk)),upper=100.*np.sqrt(bound)))
    for task in dict.fromkeys(e['task']for e in out):
        for frac in [16,4]:
            sub=[e for e in out if e['task']==task and e['coeff']=='mixed'and e['mode']=='all'and e['fraction']==frac]
            print(task,frac,' '.join('%s=%.3f/%.3f'%(e['policy'],e['rmse'],e['upper'])for e in sub),flush=True)
    for k,a in [('full',r),('summary',out)]:
        p=fn.with_name(fn.name+'_'+k+'.csv')
        assert not p.exists()
        write(p,a)
    print('verified',kind,len(r),len(out),flush=True)
if __name__=='__main__':
    k=sys.argv[1];data=[]
    if k=='plan':
        for m,a,s in itertools.product('17','mh',[307,317,327]):
            data.extend(measure(m+a,s,*planning(m,a,s),5000 if s==307 else 0))
    else:
        for name,x in commerce(sys.argv[2:]):
            data.extend(measure(name,319,*x,5000 if 'origin'not in name else 0))
    report(k,data)


"""Exact counterfactual score curves for a fixed memory capacity. No selected evaluation masks are exported."""
import os,sys,time,sqlite3,collections,functools
import value821 as evals
from value821 import run,exp,selection,bank,POLICIES,config,SIZE,N,SEED,np,syntax,ROOT,Path,sha,hx,put,load,RULES,write
OUT=ROOT/'results/program/837'
DOC=ROOT/'notes/837_pre.md'
def coefficients(vals):
    k=vals.size.bit_length()-1;assert vals.size==1<<k
    out=np.empty(k)
    for j in range(k):
        h=vals.reshape(-1,2,1<<j)
        out[j]=(h[:,1].sum()-h[:,0].sum())/vals.size
    return out
def project(mu,a):
    u=np.full(1<<len(a),mu,float)
    for j,v in enumerate(a):
        w=u.reshape(-1,2,1<<j)
        w[:,0]-=v;w[:,1]+=v
    return u
def moments(vals):
    mean=vals.mean();coef=coefficients(vals);var=vals.var();proj=project(mean,coef)
    assert np.isclose(np.mean((vals-proj)**2),var-coef@coef,atol=1e-9)
    return dict(mean=mean,var=var,coef=coef,first=coef@coef/var if var>0 else 0.)
def test():
    for n in (2,5,8):
        a=np.arange(1,n+1)
        bits=np.array([[2*int(bool(b&1<<i))-1 for i in range(n)]for b in range(1<<n)])
        x=23+bits@a
        assert np.array_equal(project(23,a),x)and moments(x)['first']==1.
        pure=bits[:,0]*bits[:,1]
        assert moments(pure)['first']==0 and moments(x*0)['var']==0
        for scale in [0,1,3,-2]:
            mixed=x+scale*pure
            assert np.array_equal(moments(mixed)['coef'],a)
            assert np.isclose(moments(mixed)['var'],scale**2+a@a)
    print('coefficients passed',flush=True)
@functools.lru_cache(None)
def independent():
    rng=np.random.default_rng(11837)
    return np.unique(np.concatenate(([0,SIZE-1],np.arange(N,dtype=np.int64),1<<np.arange(N),rng.integers(SIZE,size=245))))
def build(pred,truth,rule,cutoff,idx):
    assert set(pred['routes'])==set(truth)
    parts=collections.Counter();v=0.;a=0.;nonconstant=0;cols=[]
    for k in sorted(truth):
        route=pred['routes'][k];y=truth[k]
        success=[syntax.check(pred['proposals'][route[str(j)]],y)[1]['joint']for j in range(len(idx[k])+1)]
        exact=np.zeros(N+1,dtype=np.int64)
        for i,leaf in enumerate(idx[k],1):
            s=success[i]if rule=='always'or leaf['score']>=cutoff else success[0]
            if s:
                exact+=selection.moments(leaf)
                parts[leaf['mask'],leaf['value']]+=1
        p=exact[0]/SIZE;var=p*(1-p)
        w=exact[1:]/(2*SIZE);linear=float(w@w)
        assert 0<=linear<=var+1e-10
        v+=var;a+=linear
        nonconstant+=int(var>0);cols.append(exact/SIZE)
    scores=selection.expand(parts)
    # Direct evaluation of every active leaf for independent masks, with no shape/index conversion.
    sample=independent();check=np.zeros(len(sample),np.int64)
    for (m,r),num in parts.items():check+=num*((sample&m)==r)
    assert np.array_equal(scores[sample],check)
    exact=np.array(cols);assert scores.mean()==exact[:,0].sum()
    assert np.array_equal(coefficients(scores)*2,exact[:,1:].sum(axis=0))
    return scores,exact,dict(n=len(cols),variable=nonconstant,within_total=v,within_linear=a,within_share=a/v if v else 0.)
def get(m):
    select,stamp=selection.read(m)
    tr,_=bank.available();truth=syntax.tape();idx,receipt,digest=exp.read()
    cutoff=receipt['rule']['threshold']
    d=evals.OUT/m;check=load(d/'checked.json')
    assert check['files']['binary']==sha(d/'rows.npz')
    locked=np.load(d/'rows.npz',allow_pickle=False)
    assert check['inputs']==stamp and len(tr)==100 and len(truth)==800
    stats=[];curves=[];fitted={};assessed={}
    unaided=float(locked['D.direct'][:,0].sum())
    for p in POLICIES:
        a=config(m,p)
        data={}
        for part in ('archive','evaluation'):
            data[part],_,q=run.access(a,part)
            assert q==select['receipts'][p]
        for rule in RULES:
            x,rehearsal,t=build(data['archive'],tr,rule,cutoff,idx)
            y,exams,v=build(data['evaluation'],truth,rule,cutoff,idx)
            z=select['decisions'][p]['plans'][rule]
            assert z['maximum']==x.max()and z['nmax']==int((x==x.max()).sum())
            assert np.array_equal(locked['value.'+p+'.'+rule][:,:,0],exams)
            assert z['mean']==x.mean()and locked[p+'.'+rule+'.uniform'][:,0].sum()==y.mean()
            for k,i in z['decisions'].items():
                assert y[i]==locked[p+'.'+rule+'.'+k][:,0].sum()
                assert x[i]==z['checks'][k]
            fitted[m,p,rule]=x;assessed[m,p,rule]=y
            train=moments(x);test=moments(y)
            optimal=x==x.max()
            acc=y[optimal];mean=y.mean()
            cov=(x-x.mean())@(y-mean)/SIZE
            norm=np.sqrt(train['var']*test['var'])
            first=train['coef']@test['coef']
            base=dict(model=m,history=p,rule=rule)
            stats.append(dict(**base,train_mean=train['mean']/100,train_sd=train['var']**.5/100,train_first=train['first'],
                   mean=mean/800,sd=test['var']**.5/800,first=test['first'],minimum=y.min()/800,maximum=y.max()/800,
                   gain=(y.max()-mean)/800,direct=unaided/800,beats=int(np.count_nonzero(y>unaided)),ties=int(np.count_nonzero(y==unaided)),
                   corr=cov/norm if norm else 0.,linear_corr=first/norm if norm else 0.,tied=len(acc),
                   low_tied=acc.min()/800,high_tied=acc.max()/800,avg_tied=acc.mean()/800,chosen=y[z['decisions']['joint']]/800,**v))
            for z0 in sorted(np.unique(x)):
                w=y[x==z0]
                curves.append(dict(**base,calibration=z0/100,num=len(w),mean=w.mean()/800,sd=w.std()/800,minimum=w.min()/800,maximum=w.max()/800))
        print('checked',m,p,flush=True)
    return stats,curves,fitted,assessed,sha(d/'checked.json')
def pairings(fitted,assessed):
    out=[]
    for rule in RULES:
        keys=sorted(t for t in fitted if t[-1]==rule)
        x=np.stack([fitted[k]for k in keys]).astype(float)
        y=np.stack([assessed[k]for k in keys]).astype(float)
        top=(x==x.max(axis=1,keepdims=True)).astype(float)
        scores=(top/top.sum(axis=1,keepdims=True))@y.T/800
        def unit(a):
            a=a-a.mean(axis=1,keepdims=True);sd=np.sqrt((a*a).sum(axis=1,keepdims=True))
            return a/np.where(sd>0,sd,1)
        x=unit(x);y=unit(y)
        corr=x@y.T;check=y@y.T
        for i,(m,p,_)in enumerate(keys):
            for j,(n,q,_)in enumerate(keys):
                out.append(dict(rule=rule,cal_model=m,cal_history=p,model=n,history=q,corr=corr[i,j],evaluation_corr=check[i,j],tied_score=scores[i,j]))
    return out
def main(ms):
    test();syntax.test()
    tables=collections.defaultdict(list);fits={};exam={};refs={}
    for m in ms:
        s,c,f,e,r=get(m)
        tables['summary'].extend(s);tables['curve'].extend(c);fits.update(f);exam.update(e);refs[m]=r
    tables['transfer']=pairings(fits,exam)
    for s in tables['summary']:
        ident=s['model'],s['history']
        u,=[z for z in tables['transfer']if (z['cal_model'],z['cal_history'])==(z['model'],z['history'])==ident and z['rule']==s['rule']]
        assert abs(u['corr']-s['corr'])<1e-8 and np.isclose(u['tied_score'],s['avg_tied'])
    OUT.mkdir(exist_ok=False,parents=True)
    print('verified',put(OUT/'checked.json',dict(histories=refs,job=os.environ['SLURM_JOB_ID'],code=sha(Path(__file__)),
                  design=sha(DOC),files={k:write(OUT/(k+'.csv'),v)for k,v in tables.items()})))
if __name__=='__main__':os.umask(0o077);main(sys.argv[1:])

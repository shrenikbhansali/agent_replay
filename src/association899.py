"""Do signed gradients at the shared start predict the changes after 78 AdamW steps?"""
import sqlite3,os,sys,csv,math,itertools
import forecast898 as fore
from forecast898 import ROOT,Path,sha,load,put,report,np
import matrix847 as truth
OUT=ROOT/'results/program/899'
KEY='interaction_cos'
def read(p):
    with p.open()as f:return list(csv.DictReader(f))
def inputs(m):
    scores,pairs,signature=fore.access(m)
    folder=truth.OUT/m;p=folder/'checked.json';z=load(p)
    assert z['model']==m and z['code']['matrix847.py']==sha(Path(truth.__file__))
    def data(k):
        f=folder/(k+'.csv')
        assert sha(f)==z['files'][k]
        return read(f)
    assert z['rows']==list(truth.ALL)
    return scores,pairs,data('matrix'),data('full'),dict(kernel=signature,refit=sha(p),source=sha(Path(__file__)))
def rankbase(x):
    """Basis for weighted midranks (minus 0.5), including ties and duplicated sources."""
    table=np.atleast_2d(x)
    if x.ndim==1:table=x[:,None]
    assert table.ndim==2 and np.isfinite(table).all()
    u=table.ravel()
    rows=[]
    for row in np.sort(table,axis=1):
        rows.append((np.searchsorted(row,u,'left')+np.searchsorted(row,u,'right'))*.5)
    return np.array(rows)
def ranks(x):
    q=x.ravel();t=np.sort(q)
    return (np.searchsorted(t,q,'left')+np.searchsorted(t,q,'right'))/2
def pearson(x,y):
    a=x.ravel()-np.mean(x);b=y.ravel()-np.mean(y)
    d=float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(a@b)/d if d>0 else np.nan
def spearman(x,y):return pearson(ranks(x),ranks(y))
def distribution(x,y,weights):
    assert x.shape==y.shape and x.shape[0]==weights.shape[1]
    a,b=rankbase(x),rankbase(y)
    size=int(x.size/x.shape[0])
    step=500 if size>1 else 10000
    output=[]
    for j in range(0,len(weights),step):
        w=weights[j:j+step]
        n=w.sum(1,keepdims=True)*size
        # The mean of zero-based midpoints plus 0.5 is n/2 for any replication scheme.
        u=w@a-n/2;v=w@b-n/2
        wp=np.repeat(w,size,axis=1)
        den=np.sqrt(np.sum(wp*u*u,1)*np.sum(wp*v*v,1))
        output.append(np.divide(np.sum(wp*u*v,1),den,out=np.full(len(w),np.nan),where=den>0))
    return np.concatenate(output)
def ci(d):
    valid=np.isfinite(d)
    lo,hi=np.quantile(d[valid],[.025,.975])if valid.any()else(np.nan,np.nan)
    return lo,hi,int(valid.sum())
def tertile(x,y):
    k=np.lexsort((np.arange(len(x)),x))
    return np.mean(y[k[-12:]])-np.mean(y[k[:12]])
def estimate(x,y,w,ref=None):
    r=distribution(x,y,w);a,b,n=ci(r)
    p=spearman(x,y);pear=pearson(x,y)
    delta=hi=lo=valid=''
    if ref is not None:
        delta=ref[0]-p;lo,hi,valid=ci(ref[1]-r)
    return dict(spearman=p,lo=a,hi=b,draws=n,pearson=pear,main_minus=delta,dlo=lo,dhi=hi,paired=valid),r
def geometry(rows,src,tgt,key,shape):
    x=np.full(shape,np.nan)
    for r in rows:
        i,j=int(r[src]),int(r[tgt])
        assert np.isnan(x[i,j])
        x[i,j]=float(r[key])
    assert np.isfinite(x).all()
    return x
def off(x):
    return np.stack([np.delete(row,i)for i,row in enumerate(x)])
def analyze(m,scores,pairs,matrix,full):
    sig,ids=truth.patterns()
    w=np.rint(truth.bootstrap()*37)
    assert w.shape==(10000,37)and np.all(w.sum(1)==37)
    assert list(map(int,[z['api']for z in scores]))==list(range(37))
    assert [z['key']for z in scores]==truth.sweep.mapping()[0][:37]
    pred={k:np.array([float(z[k])for z in scores])for k in scores[0]if k not in ('api','key','release')}
    forecasts={k:geometry(pairs,'src','target',k,(37,50))for k in pairs[0]if k not in ('src','target')}
    out=[dict(**z)for z in scores];core=[];other=[];joint=[]
    for group in ('all','memory'):
        for measure in ('joint','method','arguments'):
            target=geometry([q for q in matrix if q['group']==group and q['metric']==measure],'src','target','effect',(37,50))
            y=target.diagonal()
            z=dict(model=m,group=group,metric=measure)
            for i in range(37):out[i][group+'_'+measure]=y[i]
            ref=None
            for key in [KEY]+sorted(set(pred)-{KEY}):
                x=pred[key]
                stats,r=estimate(x,y,w,ref)
                if key==KEY:ref=stats['spearman'],r
                core.append(dict(**z,predictor=key,**stats,upper_lower=tertile(x,y),
                           pos=int((x>0).sum()),neg=int((x<0).sum()),zero=int((x==0).sum())))
            if group!='all'or measure!='joint':continue
            actual=geometry([dict(q,k=int(q['arm'][1:])-1)for q in full if q['group']==group and q['metric']==measure and q['arm'][0]=='G'],
                            'k','target','value',(3,50))[:,ids]
            for key,M in forecasts.items():
                if not key.endswith('_cross'):
                    a=off(M);b=off(target)
                    stats,r=estimate(a,b,w)
                    rank=np.array([spearman(p,q)for p,q in zip(a,b,strict=True)])
                    pear=np.array([pearson(p,q)for p,q in zip(a,b,strict=True)])
                    valid=np.isfinite(rank)
                    if valid.any():
                        q=rank[valid];v=w[:,valid];n=v.sum(1)
                        draws=np.divide(v@q,n,out=np.full(len(n),np.nan),where=n>0)
                        lo,hi,_=ci(draws);avg=q.mean()
                    else:avg=lo=hi=np.nan
                    other.append(dict(**z,predictor=key,**stats,source_rho=avg,source_lo=lo,source_hi=hi,
                                  source_r=float(pear[valid].mean())if valid.any()else np.nan,sources=int(valid.sum())))
                for kind,x in [('all',sig@M[:,ids]),('own',sig[:,ids]*M.diagonal()[None,ids])]:
                    for j in range(4):
                        p=slice(None)if j==0 else [j-1]
                        a=x[p];b=actual[p];c=sig[p][:,ids]
                        joint.append(dict(**z,predictor=key,predict=kind,rep=j,agreement=np.mean(np.sign(a)==np.sign(b)),
                            pos=int((b>0).sum()),neg=int((b<0).sum()),zero=int((b==0).sum()),n=a.size,
                            rho=spearman(a,b),pearson=pearson(a,b),aligned_rho=spearman(a*c,b*c)))
            print('rank',m,group,measure,ref[0],flush=True)
    return dict(scores=out,correlations=core,spillover=other,global_signs=joint)
def test():
    fore.synthetic()
    rng=np.random.default_rng(3923)
    for shape in [(37,),(37,9),(37,49)]:
        w=rng.multinomial(37,[1/37]*37,200)
        a=rng.normal(size=shape)
        b=rng.integers(0,6,shape)
        for x,y in ((a,b),(b,-b),(a,a),(a,np.ones(shape))):
            f=distribution(x,y,w)
            z=[spearman(np.repeat(x,r,axis=0),np.repeat(y,r,axis=0))for r in w]
            assert np.allclose(f,z,equal_nan=True)
    assert abs(spearman(np.array([1,2,2,3]),np.array([1,2,3,4]))-math.sqrt(.9))<1e-10
    print('Midranks, repeated APIs and ties verified')
    # Simulate the CSV interface of both studies with a known diagonal relationship.
    sig,idx=truth.patterns()
    names=truth.sweep.mapping()[0]
    p=rng.normal(size=(37,50))
    p[np.arange(37),np.arange(37)]=np.arange(37)
    scores=[dict(api=i,key=names[i],release=1,interaction_cos=i/37,mean_cos=-i/37) for i in range(37)]
    pairs=[dict(src=i,target=j,interaction=p[i,j],interaction_cross=p[i,j])for i,j in np.ndindex(p.shape)]
    matrix=[dict(group=g,metric=k,src=i,target=j,effect=p[i,j])for g in ('all','memory')
            for k in ('joint','method','arguments')for i,j in np.ndindex(p.shape)]
    full=[dict(group='all',metric='joint',arm='G'+str(z+1),target=j,value=(sig[z]@p[:,j]))
          for z,j in np.ndindex((3,50))]
    r=analyze('test',scores,pairs,matrix,full)
    for e in r['correlations']:
        assert np.isclose(e['spearman'],1 if e['predictor']==KEY else -1)
        assert e['draws']==10000
        if e['predictor']!=KEY:assert np.isclose(e['dlo'],2)
    for e in r['spillover']:assert np.isclose(e['source_rho'],1)
    for e in r['global_signs']:
        if e['predict']=='all':assert np.isclose(e['rho'],1)and e['agreement']==1
    print('Local, spillover and joint tables verified')
def main(m):
    test()
    if m=='test':return
    assert m in ('olmo7','olmo1')
    a,b,c,d,s=inputs(m)
    out=analyze(m,a,b,c,d)
    assert inputs(m)[4]==s
    root=OUT/m;root.mkdir(parents=True,exist_ok=False)
    files={k:report(root/(k+'.csv'),v)for k,v in out.items()}
    print('verified',put(root/'checked.json',dict(model=m,job=os.environ['SLURM_JOB_ID'],inputs=s,files=files)),flush=True)
if __name__=='__main__':os.umask(0o077);main(*sys.argv[1:])

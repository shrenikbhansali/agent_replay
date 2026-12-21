"""Rebuild the effects, omit databases and draws, and resample all shown estimates jointly."""
import agent_signals
from querystats import dump,csvfile
from board466 import ROOT,SEEDS,read,write,sha,Path,os
import csv,numpy as np,math
BASE=ROOT/'results/program';OUT=BASE/'498'
def inputs(m,n):
    root=BASE/str(n)/m/'all'
    z=read(root/'graded.json')
    assert all(sha(root/f)==h for f,h in z['files'].items())
    rows=list(csv.DictReader(open(root/('requests.csv'if n==483 else'subgroups.csv'))))
    data=np.load(root/'raw.npz',allow_pickle=False)
    arrays={k:data[k]for k in data.files};data.close()
    return root,rows,arrays
def run():
    assert not (OUT/'summary.csv').exists()
    rows=[];leave=[];mat=[];digests={}
    for m in ('olmo7','zd'):
        for n in (482,483,484):
            root,groups,z=inputs(m,n);digests[f'{n}/{m}']=sha(root/'graded.json')
            db=np.array([a['db']for a in groups])
            panels={'all':np.ones(len(db),bool)}if n==483 else {'primary':np.array([a['sides']=='2'for a in groups])}
            if n!=483:panels['flip']=panels['primary']&np.array([a['flip']=='1'for a in groups])
            def arr(actor,p,metric):
                def x(w):
                    return np.stack([z[w+str(k)+'_'+p+'_'+metric]for k in SEEDS])
                if actor=='M-D':return x('M')-x('D')
                return x(actor)
            effects=([('M-D','H-N','acc'),('M-D','H','alignment'),('M-D','H','acc')]if n==482 else
                [('M-D','H-N','acc'),('M-D','H-J','acc'),('M-D','H','acc')]if n==483 else
                [('M-D','A-H','acc'),('M-D','A','acc'),('M','A-H','acc'),('D','A-H','acc'),('M','A-G','acc'),('D','A-G','acc')])
            for panel,ix in panels.items():
                saved={x['contrast']:x for x in csv.DictReader(open(root/(panel+'.csv')))}
                for actor,t,f in effects:
                    name=actor+'_'+t+'_'+f;b=saved[name]
                    if n==483:
                        x=arr(actor,t,f)
                    else:
                        a,*sub=t.split('-');x=arr(actor,a,f)
                        if sub:x=x-arr(actor,sub[0],f)
                    x=x[:,ix];g=db[ix];y=x.mean(0);avg=y.mean()
                    assert x.shape==(3,int(b['n']))and abs(avg-float(b['mean']))<1e-10
                    header=dict(study=n,model=m,panel=panel,contrast=name)
                    u=sorted(set(g));per=[];dropped=[]
                    for k in u:
                        one=y[g==k].mean();omit=y[g!=k].mean()
                        per.append(one);dropped.append(omit)
                        leave.append(dict(**header,db=k,n=int((g==k).sum()),within=one,without=omit,difference=omit-avg))
                    assert abs(np.mean(per)-float(b['equal']))<1e-10
                    seeds=x.mean(1);out=(seeds.sum()-seeds)/2
                    s=np.array(per)
                    rows.append(dict(**header,n=len(g),db=len(u),mean=avg,equal=s.mean(),low=float(b['low']),high=float(b['high']),
                        draw1=seeds[0],draw2=seeds[1],draw3=seeds[2],omit_draw_min=out.min(),omit_draw_max=out.max(),
                        omit_db_min=min(dropped),omit_db_max=max(dropped),positive=int((s>1e-10).sum()),negative=int((s< -1e-10).sum())))
                    mat.append((g,y))
    d=sorted(set(v for g,y in mat for v in g));p=len(d);q=len(mat)
    assert q==42
    totals=np.zeros((p,q));counts=np.zeros((p,q))
    for j,(g,y)in enumerate(mat):
        for i,t in enumerate(d):
            totals[i,j]=y[g==t].sum();counts[i,j]=(g==t).sum()
    center=totals.sum(0)/counts.sum(0)
    assert np.allclose(center,[a['mean']for a in rows])
    b=np.random.default_rng(498).multinomial(p,[1/p]*p,size=25000)
    good=((b@counts)>0).all(1)
    samples=b[good]@totals/(b[good]@counts)
    se=samples.std(0,ddof=1);assert (se>0).all()
    scale=np.quantile(np.max(abs((samples-center)/se),1),.95)
    for j,row in enumerate(rows):row.update(se=se[j],joint_low=center[j]-scale*se[j],joint_high=center[j]+scale*se[j])
    OUT.mkdir(exist_ok=True,parents=True);csvfile(OUT/'summary.csv',rows);csvfile(OUT/'databases.csv',leave)
    print('joint',q,p,good.sum(),scale)
    print(write(OUT/'audit.json',dict(sources=digests,code=sha(Path(__file__)),family=q,groups=p,draws=int(good.sum()),scale=scale,
             files={p.name:sha(p)for p in OUT.glob('*.csv')})))
if __name__=='__main__':
    os.umask(0o077);run()

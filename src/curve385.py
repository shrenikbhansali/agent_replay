"""385. Simultaneous coverage curves for fixed menus. Question weighting, matched database resampling."""
from repsummary import ROOT,OUT,SEEDS,inputs,read,write,sha,csvfile
import csv,numpy as np
def load():
    source=OUT/'summary'/'verified.json'
    r=read(source)
    assert r['seeds']==list(SEEDS)and all(sha(source.parent/f)==k for f,k in r['files'].items())
    ref=None;A=[];tags=[]
    for s in '71':
        prior={z['contrast']:float(z['mean'])for z in csv.DictReader((source.parent/('effects_'+s+'.csv')).open())}
        cell=[]
        for seed in SEEDS:
            idx,names,x,_,kode=inputs(s,seed)
            assert kode==r['source'][s+'_'+str(seed)]
            if ref is None:ref=idx
            assert idx==ref
            tags_s=[(s,who,what)for who in ['M-D','X-D']for what in ['single','uniform2','union','chosen']]
            cols=['DMX_'+who+'_'+what for _,who,what in tags_s]
            cell.append(x[:,[names.index(n)for n in cols]])
        weights=np.stack(cell)
        assert np.allclose(weights.mean((0,1)),[prior[n]for n in cols])
        tags+=tags_s;A.append(weights)
    return np.array([d for u,d in ref]),tags,np.concatenate(A,axis=2)
def work():
    d=OUT/'joint385';d.mkdir(exist_ok=True)
    assert not (d/'manifest.json').exists()
    db,labels,x=load()
    g,k=np.unique(db,return_inverse=True)
    n=len(k);m=len(g)
    ind=np.eye(m)[k]
    weights=ind.sum(0)
    agg=np.stack([ind.T@s for s in x])
    mu=x.mean((0,1));sum_by=agg.mean(0)
    influence=(sum_by-weights[:,None]*mu)/n*np.sqrt(m/(m-1))
    se=np.sqrt((influence**2).sum(0))
    assert se.min()>0 and np.max(abs(influence.sum(0)))<1.e-11
    delete=(mu*n-sum_by)/(n-weights)[:,None]
    assert n==1244 and m==28
    # An independent 10k draw reproduction of the original paired pointwise database bootstrap.
    W=np.random.default_rng(353).multinomial(m,np.ones(m)/m,size=10000)
    original=np.quantile((W@sum_by)/(W@weights)[:,None],[.025,.975],axis=0)
    N=100000;rng=np.random.default_rng(385)
    h=rng.multinomial(m,np.ones(m)/m,size=N)
    z=rng.multinomial(3,np.ones(3)/3,size=N)/3
    two_way=np.quantile(sum((h@a)*z[:,i,None]for i,a in enumerate(agg))/(h@weights)[:,None],[.025,.975],axis=0)
    groups={'7B_M_curve':[i for i,(s,c,a)in enumerate(labels)if s=='7'and c=='M-D'and a!='chosen'],
        '7B_M_main':[i for i,(s,c,a)in enumerate(labels)if s=='7'and c=='M-D'and a!='uniform2'],
        '1B_M_curve':[i for i,(s,c,a)in enumerate(labels)if s=='1'and c=='M-D'and a!='chosen'],
        'both_M_curves':[i for i,(s,c,a)in enumerate(labels)if c=='M-D'and a!='chosen'],
        'all_curves':[i for i,(s,c,a)in enumerate(labels)if a!='chosen'],'plus_chosen':list(range(len(labels)))}
    results=[]
    for kind in ('normal','sign'):
        r=rng.standard_normal((N,m))if kind=='normal'else rng.choice([-1.,1.],size=(N,m))
        t=r@(influence/se)
        for tag,idx in groups.items():
            stat=np.max(abs(t[:,idx]),axis=1)
            critical=np.quantile(stat,.95)
            for j in idx:
                s,who,outcome=labels[j]
                row=dict(method=kind,family=tag,size=s,contrast=who,outcome=outcome,critical=critical,
                    mean=mu[j],stderr=se[j],low=mu[j]-critical*se[j],high=mu[j]+critical*se[j],
                    adjusted=(1+int((stat>=abs(mu[j]/se[j])).sum()))/(1+N),
                    paired_low=original[0,j],paired_high=original[1,j],cross_low=two_way[0,j],cross_high=two_way[1,j],
                    omit_min=delete[:,j].min(),omit_max=delete[:,j].max(),omit_argmin=g[delete[:,j].argmin()],omit_argmax=g[delete[:,j].argmax()])
                results.append(row)
                if kind=='normal'and who=='M-D'and outcome!='uniform2':
                    print('curve',tag,s,outcome,*[round(100*row[h],3)for h in ('mean','low','high','omit_min','omit_max','cross_low','cross_high')])
    rows=[dict(db=db,n=weights[i],**{'_'.join(lbl):influence[i,j]for j,lbl in enumerate(labels)})for i,db in enumerate(g)]
    csvfile(d/'effects.csv',results);csvfile(d/'influence.csv',rows)
    print('frozen',write(d/'manifest.json',dict(code=sha(ROOT/'src'/'curve385.py'),key=sha(OUT/'summary'/'verified.json'),
      files={f.name:sha(f)for f in d.glob('*.csv')})))
if __name__=='__main__':work()

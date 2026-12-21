"""307. Paired factorial estimates across training random seeds and toolset clusters."""
from pathlib import Path
from collections import defaultdict
import csv,itertools,hashlib,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'results/skills/graphs'
def read(p):
    with p.open()as f:return list(csv.DictReader(f))
def write(path,rows):
    assert rows and all(list(r)==list(rows[0])for r in rows)
    with path.open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def runfile(m,a,k,s):
    policy='portable'if k[0]=='P'else'uniform'
    deploy='portable'if k[1]=='P'else'live'
    if s==299:
        if k=='UP':return f'live305_{m}_{a}_uniform_portable_normal_full_299_a'
        return f'live299_{m}_{a}_{policy}_normal_full_299_'+('t'if k=='PL'else'a')
    return f'live305_{m}_{a}_{policy}_{deploy}_normal_full_{s}_{deploy[0]}{s}'
def load(m,a,k,s):
    name=runfile(m,a,k,s)
    def table(kind):return read(D/f'eval_{name}_{kind}.csv')
    allcases=table('cases');cases=defaultdict(list)
    for row in allcases:cases[row['agent']].append(row)
    ref=[(r['uid'],r['toolset'])for r in cases['full']]
    n=len(ref);assert n==dict(m=433,h=711)[a]and n==len(set(ref))
    for ag,rows in cases.items():assert ref==[(r['uid'],r['toolset'])for r in rows]
    keys=['full','model','bounded','cheap','rules','portable','memory','model_memory','shuffle']
    metrics=lambda key:np.array([float(r[key])for r in cases['full']])
    y={ag:np.array([float(r['joint'])for r in cases[ag]])for ag in keys}
    y.update(first=metrics('first'),checks=metrics('cost'),solved=metrics('solved'),nodes=metrics('nodes'))
    y['omit']=y['full']-y['portable']
    y['frozen']=y['full']-y['cheap']
    y['external']=y['full']-y['model']
    y['assignment']=y['full']-y['shuffle']
    y['contributions']=y['full']-y['portable']-y['cheap']+y['rules']
    for row in table('summary'):
        assert abs(y[row['agent']].mean()-float(row['joint']))<1.e-8
    report,=table('report')
    stages=table('stages')
    assert int(report['steps'])==96 and len(stages)==4
    weights=np.array([int(z['train'])for z in stages])
    assert weights[-1]==int(report['train'])and np.all(np.diff(weights)>0)
    cost=dict(size=m,area=a,seed=s,key=k,name=name,**report)
    return ref,y,cost
def factorial(y):
    x=dict(y)
    x.update(total=y['PP']-y['UL'],practice=y['PP']-y['UP'],
            refit=y['UP']-y['UL'],only=y['PL']-y['UL'],refit_after=y['PP']-y['PL'],
            interaction=y['PP']-y['UP']-y['PL']+y['UL'])
    return x
def stats(names,X,y,gseed=307,nboot=8000):
    # X has shape comparisons x seeds x tasks. Estimate a request-weighted performance difference, drawing whole groups.
    g,i=np.unique(y,return_inverse=True)
    n=len(g);s=X.shape[1];sizes=np.bincount(i)
    totals=np.zeros((n,len(names),s))
    np.add.at(totals,i,X.transpose(2,0,1))
    rng=np.random.default_rng(gseed)
    u=rng.multinomial(n,np.full(n,1./n),size=nboot)
    t=u@sizes
    v=(u@totals.mean(2))/t[:,None]
    low,high=np.quantile(v,[.025,.975],axis=0)
    means=X.mean(2)
    assert np.allclose(totals.sum(axis=0)/len(y),means)
    estimate=means.mean(1)
    loo=(totals.sum(0).mean(-1)[None,:]-totals.mean(-1))/(len(y)-sizes)[:,None]
    alt=(totals/sizes[:,None,None]).mean(axis=(0,2))
    # Diagnostic only, few seeds. Cross both sources of variation as a nonparametric sensitivity check.
    bootseed=rng.multinomial(s,np.full(s,1./s),nboot)/s
    both=np.zeros_like(v)
    for j in range(s):
        both+=(u@totals[:,:,j])/t[:,None]*bootseed[:,j,None]
    dbl=np.quantile(both,[.025,.975],axis=0)
    return [dict(metric=m,contrast=k,n=len(y),sets=n,seeds=s,avg=estimate[j],low=low[j],high=high[j],
               equal=alt[j],min_seed=min(means[j]),max_seed=max(means[j]),sd=means[j].std(ddof=1)if s>1 else 0.,
               min_omit=min(loo[:,j]),max_omit=max(loo[:,j]),both_low=dbl[0,j],both_high=dbl[1,j])for j,(m,k) in enumerate(names)]
def run(m,a,seeds):
    cols=[];by=[];prices=[];guide=None
    for s in seeds:
        res={}
        for k in ['PP','UP','PL','UL']:
            ref,res[k],report=load(m,a,k,s)
            if guide is None:guide=ref
            assert guide==ref
            prices.append(report)
        for r in res.values():assert list(res['PP'])==list(r)
        cur={}
        for metric in res['PP']:
            tab=factorial({k:d[metric]for k,d in res.items()})
            for k,v in tab.items():
                cur[metric,k]=v
                by.append(dict(size=m,area=a,seed=s,metric=metric,contrast=k,value=v.mean()))
        cols.append(cur)
    X=np.stack([list(q.values())for q in cols],axis=1)
    groups=[v for u,v in ref]
    summary=stats(list(cols[0]),X,groups)
    tag='factor307_'+m+'_'+a+'_'+('discovery'if seeds==[299]else 'repeat'if seeds==[307,317,327]else '-'.join(map(str,seeds)))
    write(D/(tag+'_summary.csv'),summary)
    write(D/(tag+'_seed.csv'),by)
    write(D/(tag+'_charges.csv'),prices)
    for x in summary:
        if x['metric']in ('full','model')and x['contrast']in ('total','practice','refit','interaction'):
            print(tag,x['metric'],x['contrast'],*[round(100*x[k],2)for k in ('avg','low','high','min_seed','max_seed')],flush=True)
    print('verified',tag,len(by),len(summary),len(prices),flush=True)
if __name__=='__main__':
    for m in sys.argv[1]:
        for a in sys.argv[2]:
            for q in sys.argv[3:]:run(m,a,list(map(int,q.split(','))))

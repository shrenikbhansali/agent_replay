"""Averaging paired draws first. Domain-stratified bootstrap of task clusters."""
from score420 import ROOT,HERE,read,write,sha,dest,sources,refs,folder,GROUPS,csvfile,np,itertools,sys
import csv
from work420 import SEEDS
from rule420 import load
PARS=('single','union','chosen','duplicate','miss','distinct','valid','anyvalid','vote','first','known','prompt','completion','cut')
def case(s,k):
    d=folder(s,k);r=read(d/'complete.json')
    assert r['oracle']==refs()and r['decisions']==sha(dest(s,k))and read(dest(s,k))['sources']==sources(s,k)
    assert all(sha(d/q)==v for q,v in r['output'].items())
    assert all(sha(ROOT/'src'/(p+'.py'))==h for p,h in r['source'].items())
    with (d/'cases.csv').open()as f:rows=list(csv.DictReader(f))
    ids=[(r['uid'],r['group'])for r in rows]
    assert len(ids)==len(set(ids))==1144
    t={g:np.array([float(r[g])for r in rows])for g in rows[0]if g not in ('uid','group')}
    y={}
    for v,a in itertools.product('DM',GROUPS):
        g=v+'_'+a
        raw=np.stack([t[v+'.'+k]for k in a])
        assert np.allclose(raw.mean(0),t[g+'_single'])and np.array_equal(raw.max(0),t[g+'_union'])
        assert np.array_equal(raw.sum(0)-t[g+'_duplicate']-t[g+'_miss'],t[g+'_chosen'])
        for f in PARS:y[f'{a}_{v}_{f}']=t[g+'_'+f]
    for a,f in itertools.product(GROUPS,PARS):
        y[f'{a}_M-D_{f}']=y[f'{a}_M_{f}']-y[f'{a}_D_{f}']
    for a,v,f in itertools.product(GROUPS[1:],['M-D','D','M'],PARS):
        y[f'DMX-{a}_{v}_{f}']=y[f'DMX_{v}_{f}']-y[f'{a}_{v}_{f}']
    y['D_DMX-M_MCE']=y['DMX_D_chosen']-y['MCE_M_chosen']
    return ids,y,sha(d/'complete.json')
def bands(ids,y):
    tags=list(y)
    groups=np.array([g for u,g in ids]);n=len(ids)
    Z=np.stack([y[t]for t in tags],1)
    ans=[];runs={}
    for a,c,t in [('h',470,711),('m',391,433)]:
        mask=np.array([u[0]==a for u,g in ids])
        assert mask.sum()==t
        gr,idx=np.unique(groups[mask],return_inverse=True);l=len(gr);assert l==c
        count=np.bincount(idx);sums=np.zeros((l,len(tags)))
        np.add.at(sums,idx,Z[mask])
        draws=np.random.default_rng(420+ord(a)).multinomial(l,np.ones(l)/l,size=10000)
        runs[a]=(Z[mask].mean(0),(draws@sums)/(draws@count)[:,None],t)
    runs['both']=tuple(sum(v[i]*v[2]for v in runs.values())/n for i in (0,1))+(n,)
    assert np.allclose(Z.mean(0),runs['both'][0])
    for a,(mu,boot,c)in runs.items():
        lo,hi=np.quantile(boot,[.025,.975],axis=0)
        for i,k in enumerate(tags):
            ans.append(dict(area=a,contrast=k,n=c,mean=mu[i],low=lo[i],high=hi[i]))
    return ans
def run(s):
    ref=None;data=[];proof={};seeds=[]
    for k in SEEDS:
        ids,y,h=case(s,k)
        if ref is None:ref=ids
        assert ref==ids
        data.append(y);proof[str(k)]=h
        for a in ['h','m','both']:
            mask=np.array([u[0]==a or a=='both'for u,g in ids])
            seeds.append(dict(size=s,seed=k,area=a,**{j:x[mask].mean()for j,x in y.items()}))
    Y={j:np.mean([x[j]for x in data],axis=0)for j in y}
    summary=bands(ref,Y)
    d=HERE/('pooled_'+s);d.mkdir()
    csvfile(d/'paired.csv',summary);csvfile(d/'seeds.csv',seeds)
    for r in summary:
        if r['contrast']in ['DMX-MCE_M-D_chosen','DMX-MCE_M-D_union','DMX_M-D_chosen','MCE_M-D_chosen','DMX_M-D_union','MCE_M-D_union']:
            print('pooled',s,r['area'],r['contrast'],*[round(100*r[j],3)for j in ('mean','low','high')])
    print('frozen',s,write(d/'complete.json',dict(inputs=proof,code=sha(ROOT/'src'/'pool420.py'),
        output={p.name:sha(p)for p in d.glob('*.csv')})))
if __name__=='__main__':run(sys.argv[1])

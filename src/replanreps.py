"""334. Three practice seeds with the same first-pass verifier."""
from replanstats import cases,load,world,table,boot,OUT,csvread
import numpy as np
def run(m,a):
    z,T=load(m,a);y,g,n=world(z,'dev')
    base=cases(m,a,'off','portable','307',z)[2]
    group={};setups={};results=[];data={}
    for s in (307,317,327):
        summary,phases,ts=cases(m,a,'uniform','portable',str(s),z)
        for (k,x),vals in ts.items():
            if x!='first':continue
            data.setdefault(k,[]).append(vals)
            results.append(dict(seed=s,m=m,a=a,k=k,n=len(g),wins=int(vals.sum()),first=vals.mean(),off=base[k,x].mean(),
                outside=int(vals[y.sum(1)==0].sum()),approved=int(summary['pool']),checks=int(summary['checks']),steps=int(summary['steps'])))
    agg={k:np.mean(x,axis=0)for k,x in data.items()}
    for k,u in agg.items():
        group['uniform-'+k]=u
        group['vs_frozen-'+k]=u-base[k,'first']
        group['full_vs-'+k]=agg['full']-u
    prior=csvread(OUT/f'fit336_{m}_{a}_all_cases.csv')
    assert [r['uid']for r in prior]==z['dev']
    for k in ('hit','full','noread','rules','cold'):
        group['336_'+k+'_vs_practice']=np.array([int(r[k])for r in prior])-agg['full']
    rows=boot(group,g)
    print(m,a,[round(u.mean()*100.,2)for u in data['full']],[(v['contrast'],*[round(v[j]*100.,2)for j in ('mean','low','high')])for v in rows if v['contrast']in('vs_frozen-full','336_full_vs_practice')],flush=True)
    for suffix,tab in [('values',results),('groups',rows),('cases',[dict(uid=u,group=g[i],**{k:vals[i]for k,vals in agg.items()})for i,u in enumerate(z['dev'])])]:
        path=OUT/f'repeated334_{m}_{a}_{suffix}.csv'
        assert not path.exists()
        table(path,tab)
if __name__=='__main__':
    for m in ['1','7']:
        for a in ['m','h']:run(m,a)

"""Clustered diagnostic contrasts for the cross-catalogue transfer tests."""
import csv,numpy as np,sys
from collections import defaultdict
from graph_store import OUT
from api_report import save
def readrows(path):
    with path.open()as f:return list(csv.DictReader(f))
def clusters(y,z,seed=287,nboot=4000):
    keys,idx=np.unique(y,return_inverse=True)
    assert z.ndim==2 and z.shape[0]==len(y)
    g=len(keys)
    ysize=np.bincount(idx)
    group=np.zeros((g,z.shape[1]))
    np.add.at(group,idx,z)
    means=group/ysize[:,None]
    rng=np.random.default_rng(seed)
    samples=rng.multinomial(g,np.full(g,1./g),size=nboot)
    boot=(samples@group)/(samples@ysize)[:,None]
    a,b=np.quantile(boot,[.025,.975],axis=0)
    loo=(group.sum(axis=0)[None,:]-group)/(len(idx)-ysize)[:,None]
    return [dict(n=len(y),sets=g,avg=x,low=l,high=h,equal=eq,min_omit=mn,max_omit=mx)
          for x,l,h,eq,mn,mx in zip(z.mean(axis=0),a,b,means.mean(axis=0),loo.min(axis=0),loo.max(axis=0))]
def summarize():
    out=[]
    for a in 'mh':
        data={}
        for m in '17':
            by=defaultdict(list)
            for row in readrows(OUT/f'swap287_olmo{m}_{a}_off_both_286_a_primary_cases.csv'):
                by[row['neural']+'_'+row['arm']].append(row)
            data[m]=by
        ids=[(r['uid'],r['toolset'],r['external'])for r in data['1']['prior_none']]
        assert all(ids==[(r['uid'],r['toolset'],r['external'])for r in rows]for t in data.values()for rows in t.values())
        for metric in ('joint','jointtree','first','solved','nodes','path'):
            z={m:{k:np.array([float(r[metric])for r in rows])for k,rows in v.items()}for m,v in data.items()}
            for m,g in z.items():
                other=z['1'if m=='7'else'7']
                assert np.array_equal(g['swap_none'],other['prior_none'])and np.array_equal(g['zero_lexical'],other['zero_lexical'])
                c={**g}
                for k,v,w in [('effect','prior_code','prior_none'),('mixed','prior_code','prior_mixed'),
                       ('no_model','zero_code','zero_lexical'),('model','prior_code','zero_code'),
                       ('memory','prior_bridge','prior_code'),('pure','prior_memory','prior_none'),
                       ('match','prior_bridge','prior_permute'),('address','prior_bridge','prior_shuffle'),
                       ('id','prior_bridge','prior_exact'),('local','prior_local','prior_code'),
                       ('change','prior_code','prior_stage1'),('swap','swap_code','swap_none')]:c[k]=g[v]-g[w]
                c['source']=g['prior_code']-other['swap_code']
                c['interaction']=g['prior_code']-g['prior_none']-g['zero_code']+g['zero_none']
                c['plus_prior']=g['prior_code']-g['prior_mixed']-g['zero_code']+g['zero_lexical']
                for subset in ['all','external']:
                    mask=np.array([subset=='all'or bool(int(r[2]))for r in ids])
                    description=dict(model=m,source=a,target='h'if a=='m'else'm',subset=subset,metric=metric)
                    v=clusters([r[1]for r,t in zip(ids,mask)if t],np.stack(list(c.values()),axis=1)[mask])
                    for k,t in zip(c,v):
                        out.append(dict(**description,test=k,**t))
                        if metric=='joint'and k in ('effect','memory','source','model')and(subset=='all'or k=='effect'):
                            print(m,a,subset,k,t['n'],t['sets'],*[round(t[q]*100,2)for q in ('avg','low','high')],flush=True)
    save(OUT/'transfer287_summary.csv',out)
if __name__=='__main__':summarize()

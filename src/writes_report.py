"""Pilot fixed-schedule comparison of history capture strategies."""
from factor307 import D,read,write,stats
import numpy as np,itertools,sys
def index(m,a,n,w):return f'write316_{m}_{a}_uniform_{w}_portable_normal_{n}_299_d'
def tables(m,a,n,w):
    name=index(m,a,n,w)
    def load(k):return read(D/('eval_'+name+'_'+k+'.csv'))
    all_rows=load('cases')
    report,=load('report')
    stages=load('stages')
    assert len(stages)==n and int(report['steps'])==96
    if w!='fresh':assert all(int(row['review'])==192 for row in stages)
    elif w=='fresh':assert all(row['review']==row['eligible']for row in stages)
    rows=[x for x in all_rows if x['agent']=='full']
    ref=[(r['uid'],r['toolset'])for r in rows]
    actual={k:np.array([float(z['joint'])for z in all_rows if z['agent']==k])for k in ('full','model','rules','portable','cheap')}
    for k in actual:assert [(z['uid'],z['toolset'])for z in all_rows if z['agent']==k]==ref
    assert int(report['train'])==int(stages[-1]['train'])
    return actual,ref,dict(m=m,a=a,n=n,arm=w,name=name,**{k:float(arr.mean())for k,arr in actual.items()},**report)
def run(group):
    prices=[];paired=[]
    for m,a,n in group:
        A={};R={};ref=None
        for w in ['fresh','arrival','visible','zero']:
            z,r,c=tables(m,a,n,w)
            if ref is None:ref=r
            assert ref==r
            A[w]=z;R[w]=c
            prices.append(c)
        cells={}
        for k in A[w]:
            for t in A:cells[k,t]=A[t][k]
            for u,v in [('arrival','fresh'),('arrival','zero'),('arrival','visible'),('visible','zero'),('fresh','zero')]:
                cells[k,u+'-'+v]=A[u][k]-A[v][k]
        for c in R.values():
            for field in ['probes','stream_tokens','wall','review','checks','acting','train']:
                c[field+'_saving']=1.-float(c[field])/float(R['fresh'][field])
            print(m,a,n,c['arm'],*[round(c[k]*100,2)for k in ['full','model','stream_tokens_saving','probes_saving']],c['stream_tokens'],c['review'],c['pool'],c['checks'],flush=True)
        out=stats(list(cells),np.stack(list(cells.values()))[:,None,:],[g for u,g in ref],316,8000)
        paired.extend(dict(size=m,area=a,rounds=n,**r)for r in out)
    write(D/'writes316_cost.csv',prices);write(D/'writes316_paired.csv',paired)
    print('verified',len(prices),len(paired),flush=True)
if __name__=='__main__':
    run([('1','m',4),('1','h',4),('7','m',4),('7','h',4),('1','m',12),('1','h',12)])

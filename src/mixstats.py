"""347. Paired interactions under supervised learning interventions and completed-state interventions."""
from orderstats import resample
from graphslate import ROOT,OUT,read,sha,AREACODES,load
from graph_engine import boards,references
from graphonestats import world
from structstats import score
from shop_summary import boot
from factor307 import write
import numpy as np,sys
def records(m,a,t):
    d,=[d for d in (ROOT/'runs').glob(f'mix347_{m}_{a}_{t}_*')if(d/'verified.json').exists()]
    v=read(d/'verified.json')
    assert v['code']==sha(ROOT/'src'/'mixcheck.py')and v['src']==sha(d/'complete.json')
    cfg=read(d/'complete.json')
    choices={}
    for k,sig in cfg['plans'].items():
        assert sig==sha(d/(k+'.json'))
        choices[k]=read(d/(k+'.json'))
    return choices,cfg
def row(m,a,t,ref,n):
    P,Z=records(m,a,t)
    data={k:score(ref,v)for k,v in P.items()}
    values={k:v[0]for k,v in data.items()};rows=[];pairs={}
    for k,x in data.items():
        rows.append(dict(m=m,a=a,order=t,job=Z['job'],name=k,joint=x[0].mean(),nodes=x[1].mean(),edges=x[2].mean(),
            short=x[0][n==2].mean(),long=x[0][n>2].mean(),gradient=Z['states'].get(k,{}).get('gradient',-1.)))
    effects={'positive':values['BP'],'binary':values['full'],'binary_gain':values['full']-values['BP']}
    for kind in ['routed','fixed','reset','swap']:
        tags=['BP']+[kind+x for x in ['100','010','110']]
        u,w,r,b=[values[k]for k in tags]
        t1=b-w-r+u
        changes=dict(w=w-u,r=r-u,both=b-u,wr=t1,addw=b-r,addr=b-w,vsfull=b-values['full'])
        for idx,metric in [(1,'nodes'),(2,'edges')]:
            y0,yw,yr,yb=[data[k][idx]for k in tags]
            changes[metric+'_wr']=yb-yw-yr+y0
        acts=[]
        for uid in ref:
            a0,x,y,both=[P[k][uid]for k in tags]
            same=(a0==x and y==both)or(a0==y and x==both)
            acts.append([float(not same),float(x!=a0),float(y!=a0),float(both!=a0),float(x==a0==y and both!=a0)])
        for k,v in zip(('active','changedW','changedR','changedWR','new'),np.array(acts).T):changes[k]=v
        effects.update({kind+'_'+k:v for k,v in changes.items()})
    for stem in ['fixed','reset','swap']:
        for k in ('w','r','both','wr'):effects[stem+'_minus_routed_'+k]=effects[stem+'_'+k]-effects['routed_'+k]
    return effects,rows
def run(m,a):
    z,_=load(m,a);Y,g,n=world(z,'dev')
    area=AREACODES[a];ref=references(area,'dev',boards(area,'dev'))
    values=[];rows=[];per=[]
    for j in range(8):
        out,p=row(m,a,str(j)+'_v1',ref,n)
        rows.extend(p);values.append(out)
        per.append(dict(m=m,a=a,order=j,**{k:t.mean()for k,t in out.items()}))
    mean={k:np.mean([u[k]for u in values],axis=0)for k in out}
    mat=np.stack([np.column_stack([val[k]for k in mean])for val in values])
    groups=boot(mean,g)
    lo,hi=resample(mat,g)
    for i,(k,r)in enumerate(zip(mean,groups)):
        assert r['contrast']==k
        x=mat[:,:,i].mean(1)
        r.update(orders=len(x),positive=int((x>0.).sum()),order_min=x.min(),order_max=x.max(),order_sd=x.std(ddof=1),both_low=lo[i],both_high=hi[i])
        if k in ('routed_w','routed_r','routed_both','routed_wr','routed_vsfull','fixed_wr','reset_wr','swap_wr','fixed_minus_routed_wr'):
            print('effect',m,a,k,*[round(100*r[field],3)for field in ['mean','both_low','both_high']],r['positive'],flush=True)
    tasks=[dict(uid=u,group=g[j],n=int(n[j]),**{k:x[j]for k,x in mean.items()})for j,u in enumerate(z['dev'])]
    for k,tab in [('cases',tasks),('groups',groups),('orders',per),('rates',rows)]:
        p=OUT/f'mix347_{m}_{a}_{k}.csv';assert not p.exists()
        write(p,tab)
if __name__=='__main__':
    for k in sys.argv[1:]:run(*k)

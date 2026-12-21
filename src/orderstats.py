"""344. Varying training order and held-out tool groups separately in the same paired policy contrast."""
from graphonestats import world
from graphslate import ROOT,OUT,load,sha,read,AREACODES
from graph_engine import boards,references
from structstats import score
from shop_summary import boot
from factor307 import write
from hashlib import sha256
import numpy as np,sys
def each(m,a,j,z,ref):
    t=str(j)+'_v1'
    d,=[d for d in (ROOT/'runs').glob(f'order344_{m}_{a}_{t}_*')if(d/'transfer.json').exists()]
    verify=read(d/'transfer.json')
    assert verify['code']==sha(ROOT/'src'/'ordercheck.py') and verify['verify']==sha(d/'verified.json')
    assert read(d/'verified.json')['source']==sha(d/'complete.json')
    cfg=read(d/'complete.json')
    order=sorted(z['train'],key=lambda u:sha256(('344|%d|%s'%(j,u)).encode()).hexdigest())
    assert cfg['order']==sha256(('\n'.join(order)+'\n').encode()).hexdigest()
    raw={};extra={};wins={}
    for k,r in {**cfg['cases'],**cfg['extra']}.items():
        key={'hit':'PP','full':'BB'}.get(k,k)
        path=d/(r.get('alias',k)+'_plandev.json')
        assert sha(path)==r['dev']
        raw[key]=score(ref,read(path))[0]
        if 'stages'in r:
            log=r['stages'];wins[k]=sum(x['passed']for x in log)
            for row in log:extra[k+'_r'+str(row['idx'])]=int(row['passed'])
        elif k in ('exclusiveP','lengthP'):extra[k+'_n']=int(r['hits'])
    assert extra['hit_r0']==extra['full_r0']
    p,b,h,d0=(raw[k]for k in ('PP','PB','BP','BB'))
    changes=dict(total=d0-p,history=h-p,use=b-p,late=d0-h,cross_history=d0-b,interaction=d0-h-b+p,
                 matched=raw['exclusiveB']-raw['exclusiveP'],length=raw['lengthB']-raw['lengthP'])
    stats=dict(m=m,a=a,index=j,job=cfg['job'],P=wins['hit'],B=wins['full'],gain=wins['full']-wins['hit'],
             **{k:r.mean()for k,r in {**raw,**changes}.items()},**extra)
    return changes,stats
def resample(mat,groups):
    # mat shape [orders, tasks, effects]. Order and family draws are independent.
    g,ix=np.unique(groups,return_inverse=True)
    S,n,d=mat.shape;G=len(g)
    tot=np.zeros((S,G,d))
    for j in range(S):np.add.at(tot[j],ix,mat[j])
    lengths=np.bincount(ix)
    rng=np.random.default_rng(344)
    reps=[]
    for _ in range(20):
        fw=rng.multinomial(G,np.full(G,1./G),size=500)
        sw=rng.multinomial(S,np.full(S,1./S),size=500)
        v=(fw@tot.transpose(1,0,2).reshape(G,-1)).reshape(500,S,d)
        reps.append((v*sw[:,:,None]).sum(1)/S/(fw@lengths)[:,None])
    return np.quantile(np.concatenate(reps),[.025,.975],axis=0)
def run(m,a,norders):
    z,T=load(m,a);Y,g,n=world(z,'dev')
    area=AREACODES[a]
    ref=references(area,'dev',boards(area,'dev'))
    rows=[];vals=[]
    for j in range(norders):
        q,t=each(m,a,j,z,ref)
        vals.append(q);rows.append(t)
    mean={k:np.stack([t[k]for t in vals]).mean(0)for k in q}
    results=boot(mean,g)
    x=np.stack([np.column_stack([t[k]for k in mean])for t in vals])
    low,high=resample(x,g)
    ordr=x.mean(1)
    for i,(k,r)in enumerate(zip(mean,results)):
        assert r['contrast']==k
        r.update(orders=norders,positive=int((ordr[:,i]>0).sum()),order_sd=ordr[:,i].std(ddof=1),
            order_min=float(ordr[:,i].min()),order_max=float(ordr[:,i].max()),both_low=low[i],both_high=high[i])
        print('contrast',m,a,k,*[round(100.*r[key],3)for key in ('mean','both_low','both_high','order_min','order_max')],r['positive'],flush=True)
    print('wins',m,a,[r['gain']for r in rows],flush=True)
    cases=[dict(uid=u,group=g[i],n=int(n[i]),**{k:v[i]for k,v in mean.items()})for i,u in enumerate(z['dev'])]
    for k,table in [('groups',results),('orders',rows),('cases',cases)]:
        p=OUT/f'orders344_{m}_{a}_{norders}_{k}.csv';assert not p.exists()
        write(p,table)
if __name__=='__main__':
    for k in sys.argv[2:]:run(*k,int(sys.argv[1]))

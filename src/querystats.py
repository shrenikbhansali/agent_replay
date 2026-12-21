"""353. Score only frozen and replayed learners on dev. Cluster-bootstrap paired differences by database."""
from queryreplay import locate,ROOT,directory,sha,lookup,load,read,write
from querybasis import raw
import numpy as np,sys,os,csv
from collections import Counter
def rows(m,w,tags=('main','control','modules','positive')):
    d=directory(m,w)
    states={}
    for t in tags:
        folder,v=locate(m,w,t)
        proof=read(d/(folder.name+'_audit.json'))
        assert proof['key']==sha(folder/'complete.json')and proof['replay']==sha(ROOT/'src'/'queryreplay.py')
        for k,record in v['cases'].items():
            path=folder/(k+'.json')
            assert k not in states and k in proof['error']and sha(path)==record['record']
            states[k]=read(path)
    return states
def csvfile(file,records):
    assert len(records)
    with file.open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader();w.writerows(records)
def boot(score,db,reps=10000):
    labels,i=np.unique(db,return_inverse=True)
    n=len(labels)
    W=np.eye(n)[i]
    blocks=W.T@score
    counts=W.sum(0)
    draws=np.random.default_rng(353).multinomial(n,np.ones(n)/n,size=reps)
    z=(draws@blocks)/(draws@counts)[:,None]
    low,high=np.quantile(z,[.025,.975],axis=0)
    avg=(blocks/counts[:,None]).mean(0)
    return score.mean(0),avg,low,high
def dump(d,s,db,mask,fx):
    key=list(fx)
    x=np.stack(list(fx.values()),axis=1)[mask]
    g=db[mask];mean,avg,low,high=boot(x,g)
    out=[dict(contrast=t,n=len(x),db=len(set(g)),mean=mean[i],equal=avg[i],low=low[i],high=high[i],
        better=int((x[:,i]>0).sum()),worse=int((x[:,i]<0).sum()))for i,t in enumerate(key)]
    csvfile(d/(s+'.csv'),out)
    return {r['contrast']:r for r in out}
def stats(m,w):
    b=load(m,w)
    x=rows(m,w)
    d=directory(m,w)
    t,f=lookup(m,w)
    v,items,obs=raw(m,w)
    req=b.ids[b.n:]
    assert req==v['dev']
    db=np.array([v['work'][u]['db']for u in req])
    assert not(set(db)&{v['work'][u]['db']for u in v['stream']})
    utility=[]
    for u in req:
        result=f[u]
        utility.append([int(t[u]is not None and a is not None and a[t[u][0]]==t[u][1])for a in result])
    utility=np.array(utility,int)
    group=b.groups[b.n:]
    good=group[:,0]>=0
    offered=good.any(1)
    distinct=np.array([len(set(row)-{-1})for row in group[:,0]])
    disagree=distinct>=2
    i=np.arange(len(req))
    def choose(keys):
        a=np.asarray(keys,int)
        return np.where(a<0,0,utility[i,a])
    def vote(slot):
        a=group[:,slot]
        v=((a[:,:,None]==a[:,None,:])&good[:,None,:]).sum(2)
        return v.argmax(1)
    lm=np.full((b.total,w),-np.inf)
    lm[b.I,b.J]=b.L[b.idx]
    picks={k:np.array(r['dev'])for k,r in x.items()}
    picks.update(first=good.argmax(1),vote=vote(0),bag=vote(1),logit=lm[b.n:].argmax(1))
    fx={k:choose(a)for k,a in picks.items()}
    fx.update({f'draft{j}':utility[:,j]for j in range(w)})
    fx['attainable']=utility.max(1)
    fx['uniform']=utility.sum(1)/np.maximum(good.sum(1),1)
    fx['offered']=offered.astype(float);fx['disagree']=disagree.astype(float)
    summary=[]
    for k,r in x.items():
        h=np.array(r['bits'],int)
        calls=np.array(r['stream'])>=0
        p=np.array(r['p'])
        summary.append(dict(model=m,w=w,method=k,stream=b.n,checked=int(calls.sum()),earned=int(h.sum()),
            online=h.mean(),calibration=np.mean((h[calls]-p[calls])**2),dev=len(req),offered=int(offered.sum()),
            wins=fx[k].sum(),exact=fx[k].mean(),vary=int(disagree.sum()),different=fx[k][disagree].mean(),
            brier=np.mean((fx[k][offered]-np.array(r['pred'])[offered])**2)))
    csvfile(d/'summary.csv',summary)
    diffs={'B-'+k:fx['B']-r for k,r in fx.items()if k!='B'}
    diffs.update({k+'-'+q:fx[k]-fx[q]for k,q in [('ind','indP'),('W','Wp'),('R','Rp'),('WR','WRp'),('P','vote')]})
    diffs['wr_int']=fx['WR']-fx['W']-fx['R']+fx['zero']
    diffs['wrm_int']=fx['B']-fx['WR']-fx['RM']-fx['WM']+fx['W']+fx['M']+fx['R']-fx['zero']
    if w==6:
        previous=rows(m,4)
        base=utility[:,:4].max(1)
        assert np.array_equal(base,fx['draft0']|fx['draft1']|fx['draft2']|fx['draft3'])
        for k in ['B','P','square','WR','ind']:
            xp=choose(previous[k]['dev'])
            diffs[k+'_vs_four']=fx[k]-xp
        extra=utility[:,4:]
        for j,k in enumerate(['review','control']):
            added=extra[:,j]
            diffs[k+'_increment']=np.maximum(added,base)-base
            diffs[k+'_alone']=fx['attainable']-np.maximum(extra[:,1-j],base)
        diffs['gainCeiling']=fx['attainable']-base
        diffs['review-control']=extra[:,0]-extra[:,1]
        diffs['review-base']=extra[:,0]-utility[i,b.base[b.n:]]
        diffs['rv_vs_ctl_increment']=diffs['review_increment']-diffs['control_increment']
        diffs['reviewfail']=((~good[:,:4].any(1))*extra[:,0]).astype(int)
        diffs['controlfail']=((~good[:,:4].any(1))*extra[:,1]).astype(int)
    data={**fx,**diffs}
    allr=dump(d,'groups',db,np.ones(len(req),bool),data)
    dump(d,'different',db,disagree,data)
    csvfile(d/'cases.csv',[dict(uid=u,db=db[j],n=distinct[j],cols=good[j].sum(),
        **{k:r[j]for k,r in fx.items()})for j,u in enumerate(req)])
    stream=[]
    for j,k in [('B','P'),('ind','indP'),('B','square'),('B','WR')]:
        y,a=[np.asarray(x[z]['bits'],int)for z in (j,k)]
        stream.append(dict(lhs=j,rhs=k,same=int((y*a).sum()),only_l=int((y>a).sum()),only_r=int((a>y).sum()),
            both_changed=int(sum(c!=d0 and i==1 and j0==1 for c,d0,i,j0 in zip(x[j]['stream'],x[k]['stream'],y,a))),
            different=int(np.sum(np.asarray(x[j]['stream'])!=np.asarray(x[k]['stream'])))))
    csvfile(d/'overlap.csv',stream)
    cost=[]
    count=np.zeros((b.total,w),int);count[b.I,b.J]=b.B[b.idx]
    for label,which in [('stream',slice(None,b.n)),('dev',slice(b.n,None))]:
        for j in range(w):
            z=b.token[which,j]
            uids=b.ids[which]
            obs0=[obs[u]['meta'][j][0]for u in uids]
            cost.append(dict(split=label,action=j,requests=len(z),input=z[:,0].sum(),output=z[:,1].sum(),
                read=count[which,j].sum(),cut=sum(not items[v['work'][u]['actions'][j]]['eos']for u in uids),
                eligible=sum(z0=='ok'for z0 in obs0),executed=sum(z0!='parse'for z0 in obs0)))
    csvfile(d/'costs.csv',cost)
    print('dev',m,w,'n',len(req),'distinct',Counter(distinct),stream[0])
    for k in ('B','P','vote','zero','WR','ind','R','W','M','square','attainable','B-P','B-vote','B-WR','B-ind',
        'B_vs_four','gainCeiling','review_increment','control_increment','review-base','review-control'):
        if k in allr:print('result',m,w,k,*[round(float(allr[k][q])*100,2)for q in ('mean','low','high')])
if __name__=='__main__':stats(sys.argv[1],int(sys.argv[2]))

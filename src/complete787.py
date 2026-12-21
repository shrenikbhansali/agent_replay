"""Compare matched household copies. One set of room draws for both views and all releases."""
import sqlite3,sys,os,collections,itertools,functools,time
import mark786 as grade
from mark786 import ROOT,Path,load,sha,hx,put,sheet,write,ARMS,FIELDS
import numpy as np
OUT=ROOT/'results/program/787'
DRAWS=10000
VIEWS='DR'
TARGETS=['win','routine','joint','item','place','at15','steps','limit','invalid']
GROUPS=('all','incoming','earlier','novel','incoming_novel','earlier_novel','known')
def input_rows(m,orders):
    assert orders in ('123','1','2','3','12')
    tables={};receipts={};fees=[]
    for s in orders:
        p=grade.dest(m,s);q=p/'checked.json';z=load(q)
        assert z['pins']==grade.pins(m,s)and z['model']==m and z['order']==s
        assert all(w==sha(p/(nm+'.csv'))for nm,w in z['files'].items())
        receipts[s]=sha(q)
        rows=sheet(p/'cases.csv')
        assert len(rows)==1680*len(ARMS)
        for x in rows:
            assert x['model']==m and x['order']==s
            t=s,int(x['release']),x['case']
            a=tables.setdefault(t,{})
            assert x['arm']not in a;a[x['arm']]=x
        fees.extend(sheet(p/'fees.csv'))
    assert len(tables)==len(orders)*1680 and all(set(x)==set(ARMS)for x in tables.values())
    return tables,receipts,fees
def arrange(tables):
    keys=sorted(tables)
    baseline=[tables[k]['B']for k in keys]
    ids=sorted({x['room']for x in baseline})
    assert len(ids)==55
    rid=np.array([ids.index(x['room'])for x in baseline],int)
    cube=np.empty((len(keys),len(ARMS),2,len(FIELDS)),float)
    for r,key in enumerate(keys):
        for j,v in enumerate(ARMS):
            x=tables[key][v]
            assert all(x[u]==baseline[r][u]for u in ('case','room','goal','incoming','taught','stored','family','order','release','arrival'))
            cube[r,j]=[[float(x[w+'_'+u])for u in FIELDS]for w in VIEWS]
        assert np.all(cube[r,:,:,FIELDS.index('inputs')]==cube[r,0,:,FIELDS.index('inputs')])
    blocks={k:np.array([i for i,u in enumerate(keys)if u[:2]==k])for k in sorted({u[:2]for u in keys})}
    assert all(len(h)==84*i for (s,i),h in blocks.items())
    return keys,baseline,ids,rid,blocks,cube
def plan():
    # Effect in A vs M and matched arbitrary positions, same-total and lower-cost controls.
    contrast={'A-M':dict(A=1,M=-1),'V-U':dict(V=1,U=-1),'role':dict(A=1,M=-1,V=-1,U=1),'F-P':dict(F=1,P=-1)}
    for arm in ARMS:
        if arm!='B':contrast[arm+'-B']={arm:1,'B':-1}
    contrast['F-D']=dict(F=1,D=-1)
    return contrast
def analyze(m,orders,tables):
    keys,base,ids,rid,blocks,raw=arrange(tables)
    cond=plan()
    x=np.array([[z.get(k,0.)for k in ARMS]for z in cond.values()])
    bts=np.random.default_rng(11756).multinomial(len(ids),[1/len(ids)]*len(ids),DRAWS).astype(float)
    will=np.array([int(r['incoming'])for r in base],bool)
    old=np.array([int(r['taught'])for r in base],bool)
    mask=dict(all=np.ones(len(keys),bool),incoming=will,earlier=~will,novel=~old,incoming_novel=will&~old,
              earlier_novel=~will&~old,known=old)
    assert set(mask)==set(GROUPS)and will.sum()==420*len(orders)
    target=[FIELDS.index(k)for k in TARGETS]
    out=collections.defaultdict(list);results={}
    def levels(tag,vals):
        for j,v in enumerate(ARMS):
            for l,w in enumerate(VIEWS):
                out[tag[0]].append(dict(**tag[1],arm=v,view=w,**dict(zip(FIELDS,vals[j,l].tolist(),strict=True))))
    def evaluate(group,census,avg,dist=None):
        levels(('means',census),avg)
        means=avg[:,:,target]
        # Shape per array is (arms, views, endpoints). The third view is R minus D.
        delta=np.einsum('ca,avm->cvm',x,means)
        delta=np.concatenate([delta,delta[:,1:]-delta[:,:1]],axis=1)
        if dist is not None:
            sim=np.einsum('ca,navm->ncvm',x,dist,optimize=True)
            sim=np.concatenate([sim,sim[:,:,1:]-sim[:,:,:1]],axis=2)
            lo,hi=np.quantile(sim,[.025,.975],axis=0)
        for j,h in enumerate(cond):
            for l,w in enumerate(('D','R','R-D')):
                for n,metric in enumerate(TARGETS):
                    out['effects'].append(dict(**census,contrast=h,view=w,metric=metric,value=delta[j,l,n],
                        lo=''if dist is None else lo[j,l,n],hi=''if dist is None else hi[j,l,n]))
    for group in GROUPS:
        which=mask[group]
        if not which.any():continue
        full=group in ('all','incoming','earlier')
        strata={s:[]for s in orders}
        for (s,i),h in blocks.items():
            q=h[which[h]]
            if len(q):strata[s].append((i,q))
        strata={s:z for s,z in strata.items()if z}
        if full:assert len(strata)==len(orders)and all(len(z)==5 for z in strata.values())
        count=sum(map(len,strata.values()))
        census=dict(model=m,orders=orders,group=group,n=int(which.sum()),games=len({keys[i][2]for i in np.flatnonzero(which)}),
            rooms=len(set(rid[which])),blocks=count)
        mean=np.zeros(raw.shape[1:],float)
        dist=np.zeros((DRAWS,len(ARMS),2,len(target)))if full else None
        for s,seq in strata.items():
            unit=np.zeros_like(mean)
            for i,q in seq:
                sample=raw[q];point=sample.mean(0)
                levels(('release',dict(model=m,order=s,release=i,group=group,n=len(q))),point)
                unit+=point/len(seq)
                if full:
                    mat=sample[:,:, :,target].reshape(len(q),-1)
                    sums=np.zeros((len(ids),mat.shape[1]))
                    np.add.at(sums,rid[q],mat)
                    den=bts@np.bincount(rid[q],minlength=len(ids))
                    assert den.min()>0
                    dist+=((bts@sums)/den[:,None]).reshape(dist.shape)/(len(seq)*len(strata))
            mean+=unit/len(strata)
            levels(('byorder',dict(model=m,order=s,group=group,n=sum(len(t)for _,t in seq))),unit)
        if full:results[group]=mean,dist
        evaluate(group,census,mean,dist)
        for j,v in enumerate(ARMS):
            win=raw[which,j,:,FIELDS.index('win')]
            assert win.shape==(int(which.sum()),2)
            state=(win[:,0]+2*win[:,1]).astype(int)
            vals=np.bincount(state,minlength=4)
            out['overlap'].append(dict(**census,arm=v,neither=int(vals[0]),direct=int(vals[1]),retrieve=int(vals[2]),both=int(vals[3])))
    a,b=results['incoming'];c,d=results['earlier']
    diff=dict(model=m,orders=orders,group='incoming-earlier',n=len(keys),games=len({u[2]for u in keys}),rooms=len(ids),blocks=len(blocks))
    evaluate('incoming-earlier',diff,a-c,b-d)
    return out
def main(m,orders):
    tic=time.monotonic()
    tables,receipts,fees=input_rows(m,orders)
    result=analyze(m,orders,tables);result['costs']=fees
    dest=OUT/m/orders;dest.mkdir(exist_ok=False,parents=True)
    files={k:write(dest/(k+'.csv'),v)for k,v in result.items()}
    print('verified',put(dest/'checked.json',dict(script=sha(Path(__file__)),model=m,orders=orders,
        history=receipts,job=os.environ['SLURM_JOB_ID'],files=files,seconds=time.monotonic()-tic,draws=DRAWS)))
if __name__=='__main__':os.umask(0o077);main(*sys.argv[1:])

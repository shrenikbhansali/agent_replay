"""Local and joint changes in the value of support after the last replay. No access to validation or test."""
import sqlite3,os,sys,math,collections,itertools,functools
import one846 as run
from one846 import ROOT,Path,hx,sha,put,load,sweep,src,parts
import grade712 as scoring
from grade712 import np,write
OUT=ROOT/'results/program/847'
SINGLES=tuple('I%02d'%j for j in range(37))
NULL=('N0','N1')
GLOBAL=('G1','G2','G3')
ALL=SINGLES+GLOBAL+NULL
STATS=('joint','method','arguments','valid','strict','inputs','outputs')
DISPLAYS=src.VIEWS
assert DISPLAYS==('D','F','R','L') and set(ALL)==set(sweep.GROUPS)
def coefficient(delta):
    assert delta.shape[-2]==4
    a,b,c,d=np.moveaxis(delta,-2,0)
    effect=(a+d-b-c)/4
    assert np.allclose(4*effect,(d-b)-(c-a))and np.allclose(4*effect,(d-c)-(b-a))
    return effect
def patterns():
    labels,calendar=sweep.mapping()
    act=np.array([[sweep.policy(u,'P').get(h,0)for h in labels[:37]]for u in GLOBAL])
    assert act.shape==(3,37)and (np.abs(act).sum(axis=1)==36).all()
    keep=np.flatnonzero(act[0])
    assert all(np.array_equal(keep,np.flatnonzero(v))for v in act)
    assert np.array_equal(np.array([[sweep.policy(u,'P').get(h,0)for h in labels[:37]]for u in SINGLES]),np.eye(37,dtype=int))
    return act,keep
def reconstruct(mat,sig,index):
    assert mat.shape==(37,50)
    own=mat.diagonal()[index]
    maps=sig[:,index]
    return dict(zero=np.zeros_like(maps,dtype=float),shared=(own.sum()-own)[None,:]*maps/(len(index)-1),
                own=own[None,:]*maps,all=sig@mat[:,index])
def rms(v):return np.sqrt(np.mean(v**2))
def corr(x,y):
    a=x.ravel()-x.mean();b=y.ravel()-y.mean()
    d=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/d)if d>1e-14 else ''
def compare(target,pred,sign):
    assert target.shape==pred.shape==sign.shape
    ref=target*sign
    hyp=pred*sign
    return dict(rmse=rms(target-pred),mae=np.abs(target-pred).mean(),corr=corr(target,pred),
                align_corr=corr(ref,hyp),truth=ref.mean(),predicted=hyp.mean(),agreement=np.mean(np.sign(target)==np.sign(pred)),
                n=target.size,both_positive=int(((ref>0)&(hyp>0)).sum()),ref_positive=int((ref>0).sum()),
                model_positive=int((hyp>0).sum()))
def rowstat(i,row):
    assert i<37 and len(row)==50
    a=row[i];z=np.delete(row[:37],i)
    absolute=np.abs(row);greatest=absolute.max()
    ties=np.sum(absolute==greatest)
    return dict(own=a,off=z.mean(),off_abs=np.abs(z).mean(),off_rms=rms(z),off_max=np.max(np.abs(z)),
        new=row[37:].mean(),new_abs=np.abs(row[37:]).mean(),new_rms=rms(row[37:]),new_max=np.max(np.abs(row[37:])),
        gap=a-z.mean(),abs_gap=a-np.abs(z).mean(),share_largest=float(abs(a)==greatest)/ties)
def tests():
    sig,index=patterns()
    z=np.zeros((37,50))
    assert np.array_equal(reconstruct(z,sig,index)['all'],np.zeros((3,36)))
    rng=np.random.default_rng(11845)
    for mat in [np.eye(37,50)/4,rng.uniform(-.01,.01,(37,50)),z]:
        x=np.zeros((42,2,50,4,1))+.5
        for i in range(37):
            for j,cs in enumerate([1,-1]):
                x[i,j,:,:,0]+=.5*cs*mat[i,:,None]*np.array([1,-1,-1,1])
        for h in range(3):
            for k,y in enumerate(sig[h]):
                if y:
                    x[37+h,0]+=y*(x[k,0]-.5)
                    x[37+h,1]+=y*(x[k,1]-.5)
        y=coefficient(x[:,0]-x[:,1])[...,0]
        assert np.allclose(y[:37],mat)and np.allclose(y[-2:],0)and np.allclose(y[37:40],sig@mat)
        recon=reconstruct(y[:37],sig,index)
        assert np.allclose(recon['all'],y[37:40,index])
        if not mat.any():
            x[37:40,0,:,0,0]=.7
            glob=coefficient(x[:,0]-x[:,1])[37:40,index,0]
            assert np.allclose(glob,.05)and abs(compare(glob,recon['all'],sig[:,index])['rmse']-.05)<1e-9
        if mat[0,0]==.25:
            assert np.allclose(recon['own'],recon['all'])
            assert np.allclose(recon['shared'],recon['all'])
            assert rowstat(0,y[0])['share_largest']==1.
    print('passed isolated, null, additive, joint, tie',flush=True)
    assert rowstat(0,z[0])['share_largest']==1/50
def bootstrap():
    labels,calendar=sweep.mapping()
    z=np.zeros((10000,37));rng=np.random.default_rng(11845)
    for j in range(3):
        ids=[i for i,h in enumerate(labels[:37])if calendar[h]==j];n=len(ids)
        z[:,ids]=rng.multinomial(n,[1/n]*n,10000)
    assert np.all(z.sum(1)==37)
    return z/37
def receipt(m):
    s,sig=run.identity(m)
    docs={}
    for k in range(21):
        q='%02d'%k;p=run.dest(m,q)
        cert=load(p/'checked.json')
        d=run.folder(m,q,cert['job'])
        assert cert['run']==sha(d/'sealed.json')and cert['calls']==sha(p/'calls.json')
        u=load(d/'sealed.json')
        assert u['order']==run.names(q)and u['pins']==sig
        docs[q]=sha(p/'checked.json')
    return docs,sig
def grade(m):
    docs,sig=receipt(m)
    scoring.test()
    truth=scoring.tape()
    demos={z['key']:z for z in src.memory(3)}
    assert len(truth)==800 and len(demos)==100 and not set(truth)&set(demos)
    labels,calendar=sweep.mapping()
    taught={scoring.call(z)for z in src.old.state(3)[1]}
    full={**truth,**demos};keys=sorted(full)
    meta=[]
    for k in keys:
        g=full[k];i=labels.index(hx(g['action']))
        assert calendar[labels[i]]==g['at']
        meta.append(dict(key=k,api=i,stage=g['at'],memory=int(k in demos),
                        novel=int(bool(g['args'])and scoring.call(g)not in taught)))
    assert sum(row['novel']for row in meta if row['api']<37 and row['api']in patterns()[1])==113
    a=np.full((42,2,900,4,len(STATS)),-1,dtype=np.int32)
    disagreement=np.full((42,900,4),-1,dtype=np.int8)
    costs=[];routes=None;digests={}
    for q,stamp in docs.items():
        packets,info,cert=run.access(m,q,sig)
        assert cert==stamp
        if routes is None:routes=packets['routes']
        assert routes==packets['routes']and set(routes)==set(full)
        for u in parts(q):
            i=ALL.index(u)
            for w in 'PM':
                k=u+w
                bill=info['variants'][k];fee=bill['learn']
                costs.append(dict(model=m,group=q,source=u,side=w,job=info['job'],device=info['device'],
                          adapter=bill['adapter'],n=fee['n'],focal=fee['focal'],inp=fee['inp'],out=fee['out'],padded=fee['padded'],
                          service_in=bill['serve']['inputs'],service_out=bill['serve']['outputs']))
            for j,k in enumerate(keys):
                for h,d in enumerate(DISPLAYS):
                    ref=routes[k][d];pred=[]
                    for e,w in enumerate('PM'):
                        answer=packets['variants'][u+w][ref]
                        assert digests.setdefault(ref,answer['digest'])==answer['digest']
                        pred.append(answer['pred'])
                        _,r=scoring.check(answer,full[k])
                        r.update(inputs=answer['inputs'],outputs=answer['outputs'])
                        a[i,e,j,h]=[r[t]for t in STATS]
                    disagreement[i,j,h]=int(pred[0]!=pred[1])
    assert np.min(a)>=0 and len(costs)==84 and np.min(disagreement)>=0 and len(digests)==3600
    assert np.all(a[:,0,:,:,5]==a[:,1,:,:,5])
    assert receipt(m)==(docs,sig)
    return a,meta,disagreement,costs,docs

def reduce_panel(a,meta,disagree,group):
    avg=np.full((42,2,50,4,len(STATS)),np.nan)
    diff=np.full((42,50,4),np.nan)
    sizes=np.zeros(50,int)
    for t in range(50):
        ids=[j for j,r in enumerate(meta)if r['api']==t and (r['memory']==1 if group=='memory'else
             not r['memory']and (group=='all'or r['novel']))]
        sizes[t]=len(ids)
        if group=='all':assert len(ids)==16
        if group=='memory':assert len(ids)==2
        if not ids:continue
        avg[:,:,t]=np.take(a,ids,axis=2).mean(axis=2)
        diff[:,t]=np.take(disagree,ids,axis=1).mean(axis=1)
    return avg,diff,sizes
def tables(m,a,meta,disagree):
    result=collections.defaultdict(list)
    draws=bootstrap();sig,index=patterns()
    calendar=[sweep.mapping()[1][k]+1 for k in sweep.mapping()[0]]
    packed={}
    for group in ('memory','all','novel'):
        avg,diff,n=reduce_panel(a,meta,disagree,group)
        delta=avg[:,0]-avg[:,1]
        if group=='novel':
            cp=coefficient(np.nan_to_num(delta));cp[:,n==0]=np.nan
        else:cp=coefficient(delta)
        packed[group]=cp
        for h,metric in enumerate(STATS):
            if metric=='inputs':assert np.nanmax(np.abs(cp[...,h]))<1e-8
            mat=cp[:37,:,h];rows=[]
            for i in range(37):
                for j in range(50):
                    if n[j]==0:continue
                    z=delta[i,j,:,h]
                    result['matrix'].append(dict(model=m,group=group,metric=metric,src=i,target=j,release=calendar[i],
                        stage=calendar[j],n=n[j],effect=mat[i,j],disagreement=diff[i,j].mean(),**dict(zip(DISPLAYS,z,strict=True))))
                if n[i]==0:continue
                row=dict(source=i,release=calendar[i],calls=n[i],disagreement=diff[i,i].mean(),
                         **dict(zip(DISPLAYS,delta[i,i,:,h],strict=True)))
                if group=='novel':row['own']=mat[i,i]
                else:
                    vals=rowstat(i,mat[i]);row.update(vals)
                    result['sources'].append(dict(group=group,metric=metric,**row))
                rows.append(row)
            for w in rows[0]:
                if w in ('source','release','calls'):continue
                r=np.array([e[w]for e in rows])
                lo,hi=('','')if group=='novel'else np.quantile(draws@r,[.025,.975])
                result['effects'].append(dict(model=m,group=group,metric=metric,contrast=w,n=len(r),
                   cases=sum(e['calls']for e in rows),mean=r.mean(),lo=lo,hi=hi,gt=(r>0).sum(),lt=(r<0).sum(),eq=(r==0).sum()))
            for j,label in enumerate(GLOBAL+NULL):
                v=cp[37+j,:,h];s=diff[37+j]
                for t in np.flatnonzero(n):
                    result['full'].append(dict(group=group,metric=metric,arm=label,target=t,
                       value=v[t],n=n[t],disagreement=s[t].mean()))
                if group=='novel':continue
                result['groups'].append(dict(group=group,metric=metric,arm=label,
                   mean=v.mean(),abs=np.abs(v).mean(),rms=rms(v),maximum=np.max(np.abs(v)),
                   paired=(v[index]*sig[j,index]).mean()if j<3 else '',disagreement=s.mean()))
            if group=='novel':continue
            if metric=='joint':
                for what,b in [('replay',np.arange(37)),('paired',index),('incoming',np.arange(37,50))]:
                    exact=np.sum((n[b]*4)[None,:]*diff[40:,b].mean(2),axis=1)
                    for j,l in enumerate(NULL):
                        result['shams'].append(dict(group=group,arm=l,part=what,n=n[b].sum()*4,changed=round(exact[j]),
                        correct_shift=(delta[40+j,b,:,0].mean(axis=1)@n[b])*4))
    for h,metric in enumerate(STATS[:4]):
        actual=packed['all'][37:40,index,h]
        local=packed['all'][:37,:,h]
        for cal in ('all','memory'):
            pred=reconstruct(packed[cal][:37,:,h],sig,index)
            for name,z in pred.items():
                for rep in ('pool','1','2','3'):
                    r=slice(None)if rep=='pool'else [int(rep)-1]
                    result['accuracy'].append(dict(model=m,metric=metric,calibration=cal,rule=name,rep=rep,
                        **compare(actual[r],z[r],sig[:,index][r])))
                for j,i in enumerate(index):
                    for k in range(3):
                        result['forecasts'].append(dict(metric=metric,calibration=cal,rule=name,target=i,rep=k+1,
                            sign=sig[k,i],observed=actual[k,j],predicted=z[k,j]))
        result['archive'].append(dict(metric=metric,corr=corr(packed['memory'][:37,:,h].diagonal(),local.diagonal())))
    return result
def main(m):
    tests()
    a,meta,disagreement,fees,docs=grade(m)
    stats=tables(m,a,meta,disagreement);stats.update(meta=meta,costs=fees)
    root=OUT/m;root.mkdir(exist_ok=False,parents=True)
    paths={k:write(root/(k+'.csv'),z)for k,z in stats.items()}
    np.savez_compressed(root/'values.npz',metrics=a,disagreement=disagreement)
    paths['arrays']=sha(root/'values.npz')
    print('verified',put(root/'checked.json',dict(model=m,files=paths,job=os.environ['SLURM_JOB_ID'],
       sources=docs,design=sha(sweep.DOC),code={p.name:sha(p)for p in map(Path,[__file__,run.__file__,scoring.__file__])},
       rows=ALL,fields=STATS,displays=DISPLAYS,sides=['P','M'])))
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1:]==['test']:tests()
    else:
        for m in sys.argv[1:]:main(m)


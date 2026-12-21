"""Unit-balanced and request-balanced factorial analysis. Retain individual cells, contrasts and exposures."""
from cl_factor import *
from cl_delta_report import endpoint,save,grouped,DEST
from cl_address import load,find
import argparse
def margin(logit,correct):
    z=np.take_along_axis(logit,correct[...,None],-1)[...,0]
    other=np.where(np.eye(3,dtype=bool)[correct],-np.inf,logit).max(-1)
    return z-other

def summaries(y,z):
    return dict(**{k:v.astype(float)for k,v in indicators(z,y).items()},
            blank_margin=margin(z[:,0],y[:,0]),edited_margin=margin(z[:,2],y[:,2]),
            swing=(z[:,2]-z[:,1])[np.arange(len(z)),y[:,2]]-(z[:,2]-z[:,1])[np.arange(len(z)),y[:,0]])
def stat(z,base=None):
    k0,k1,k2,k3=z
    terms=dict(cell00=k0,cell01=k1,cell10=k2,cell11=k3,
               K=.5*(k1-k0+k3-k2),X=.5*(k2-k0+k3-k1),
               KxX=k3-k2-k1+k0,both=k3-k0,grand=z.mean(0))
    if base is not None:
        terms.update(blank=base[0],full=base[1],grand_minus_blank=z.mean(0)-base[0],zero_minus_blank=k0-base[0],
                    all_minus_full=k3-base[1],full_minus_blank=base[1]-base[0])
    return terms
def collect(model='olmo1',seeds=SEEDS):
    directory=DEST/('factor_'+model)
    reports=[];exp=[];pairs=[];unit=[];cost=[]
    for ds in DSETS:
        for seed in seeds:
            fields=dict(ds=ds,seed=seed,model=model)
            samples=labels(ds,seed)
            iv={};u={};rows=[];details=[]
            prev=find(ds,model,seed)
            t=load(prev/'complete.json')['test']
            for arm in range(4):
                files=list(ROOT.glob(f'runs/factor_{ds}_{model}_{seed}_{arm}_*/complete.json'))
                assert len(files)==1
                p=files[0].parent;d=load(files[0])
                assert d['parent']==prev.name and d['parent_hash']==sha(prev/'complete.json')
                assert d['adapter']==sha(p/'adapter/adapter_model.safetensors')
                assert all(d['test'][c]==t[c]for c in COHORTS)
                lookup=assign(ds,seed,arm)
                for topic,v in d['exposure'].items():
                    g=v['g'];j=policy(ds,seed)[g]['labels'].index(topic)
                    assert lookup[g][j]==v['x']*2+v['k']
                    exp.append(dict(**fields,arm=arm,topic=topic,**v))
                cost.append(dict(**fields,arm=arm,job=p.name,train_s=d['train_s'],total_s=d['total_s'],
                                reload=d['reload'],**d['counts']))
                for step in (N//2,N):
                    for c in ('old','new','away'):
                        z,y,ids=endpoint(p,c,step)
                        labels_z=summaries(y,z)
                        reports.append(dict(**fields,arm=arm,step=step,cohort=c,**{k:v.mean()for k,v in labels_z.items()}))
                        if c=='old':continue
                        names=np.array([samples[i]for i in ids])
                        roles=np.array([d['exposure'][v]['x']*2+d['exposure'][v]['k']for v in names])
                        q=(step,c)
                        if q not in u:
                            u[q]=(ids,y,names)
                            iv[q]={k:np.full((4,len(names)),np.nan)for k in labels_z}
                        assert np.array_equal(u[q][0],ids)and np.array_equal(u[q][1],y)
                        for k,v in labels_z.items():
                            assert np.isnan(iv[q][k][roles,np.arange(len(ids))]).all()
                            iv[q][k][roles,np.arange(len(ids))]=v
            for (s,c),vals in iv.items():
                ids,y,names=u[s,c]
                ks=list(vals)
                base=None
                if c=='new':
                    base=[]
                    for plan in ('empty','other'):
                        z,y0,ids0=endpoint(find(ds,model,seed,plan,16),c,s)
                        assert np.array_equal(ids,ids0) and np.array_equal(y0,y)
                        base.append(summaries(y,z))
                r={}
                for k in ks:
                    assert np.isfinite(vals[k]).all()
                    terms=stat(vals[k],None if base is None else [b[k]for b in base])
                    for key,v in terms.items():r.setdefault(key,{})[k]=v
                for label,scores in r.items():
                    f=dict(**fields,step=s,cohort=c,term=label)
                    a=np.stack([scores[k]for k in ks],1)
                    per=[]
                    for topic in np.unique(names):
                        m=topic==names
                        z=a[m].mean(0);per.append(z)
                        unit.append(dict(**f,topic=topic,count=int(m.sum()),**dict(zip(ks,z))))
                    for kind,point in [('intent',np.mean(per,0)),('request',a.mean(0))]:
                        pairs.append(dict(**f,weight=kind,**dict(zip(ks,point))))
                if c=='new':
                    for k in ks:
                        assert abs(r['grand'][k].mean()-np.mean([v[k]for v in reports if v['seed']==seed and v['ds']==ds and v['step']==s and v['cohort']==c]))<1e-5
    means=list(grouped(pairs,['model','ds','weight','cohort','step','term'],ks,True))
    for k,data in [('means',means),('runs',reports),('effects',pairs),('intent',unit),('exposure',exp),('costs',cost)]:save(directory/f'{k}.csv',data)
    for d in means:
        if d['weight']=='request'and d['step']==N and (d['cohort']=='new'or d['term']in ('K','X','KxX')):
            print(d['ds'],d['cohort'],d['term'],*(round(100*d[k],1)for k in ['ordinary','F','R','all5','F_min','F_max']),round(d['blank_margin'],2),round(d['swing'],2))
    print('validated',len(cost),len(unit))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',default='olmo1')
    a=p.parse_args();collect(a.model)

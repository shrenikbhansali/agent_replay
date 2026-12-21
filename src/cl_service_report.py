"""Paired-service local, external and identity effects. Equal requests per split or equal services."""
from cl_service import *
from cl_delta_report import save,grouped,endpoint,DEST
from cl_factor_report import summaries,stat
from cl_address import load,find

def collect(m='olmo1'):
    directory=DEST/('service_'+m)
    effects=[];byservice=[];runs=[];costs=[];extras=[]
    for ds,seed in product(DSETS,SEEDS):
        fields=dict(ds=ds,seed=seed,model=m)
        old=find(ds,m,seed)
        pre=load(old/'complete.json')
        lookup=index(ds,seed,'test')
        groups=side(ds,seed)
        hist=base(ds,seed)
        exp=fp(swapped(ds,seed))
        paths=[]
        for a in range(4):
            p,=ROOT.glob(f'runs/service_{ds}_{m}_{seed}_{a}_*/complete.json')
            path=p.parent;paths.append(path)
            d=load(p)
            assert d['parent']==old.name and d['parent_hash']==sha(old/'complete.json')
            assert d['adapter']==sha(path/'adapter/adapter_model.safetensors')
            assert all(d['test'][c]==pre['test'][c] for c in COHORTS)
            assert d['test']['swap']['fp']==exp
            rows,info=histories(ds,seed,a,hist)
            assert fp(rows)==d['train']['fp']
            expected=json.loads(json.dumps(info))
            assert all(d[k]==v for k,v in expected.items()),(a,ds,seed,expected)
            costs.append(dict(**fields,arm=a,job=path.name,train_s=d['train_s'],total_s=d['total_s'],
                              reload=d['reload'],memos=d['memos'],boardhash=d['boardhash'],**d['counts']))
        for a in range(2):
            da,db=[load(paths[j]/'complete.json')for j in (a,a+2)]
            assert da['boardhash']==db['boardhash']
            assert da['train']['tokens']==db['train']['tokens']
        for step in (N//2,N):
            outcome={};controls=[]
            for j,version in enumerate(('empty','other')):
                z,y,u=endpoint(find(ds,m,seed,version,B),'new',step)
                if j==0:
                    ids=u;target=y
                    tag=np.array([lookup[k][0]for k in ids])
                    which=np.array([groups.get(g,-1)for g in tag]);paired=which>=0
                assert np.array_equal(ids,u) and np.array_equal(target,y)
                controls.append(summaries(y,z))
            for a,path in enumerate(paths):
                for c in ('old','new','swap'):
                    z,y,u=endpoint(path,c,step)
                    scores=summaries(y,z)
                    keys=list(scores)
                    runs.append(dict(**fields,step=step,arm=a,cohort=c,**{k:v.mean()for k,v in scores.items()}))
                    if c=='old':continue
                    assert np.array_equal(ids,u) and np.array_equal(target,y)
                    # The local bits mark exposure. A service on side zero gets both exposures under arm 0.
                    role=np.where(which==1,a,3-a)
                    for k,v in scores.items():
                        val=outcome.setdefault((c,k),np.full((4,len(tag)),np.nan))
                        assert np.isnan(val[role,np.arange(len(v))]).all()
                        val[role,np.arange(len(v))]=v
            series={}
            for k in keys:
                ref=[r[k]for r in controls]
                local={}
                for view in ('new','swap'):
                    z=outcome[view,k]
                    assert np.isfinite(z).all()
                    t=stat(z,ref if view=='new'else None)
                    t['Xgiven0']=z[2]-z[0];t['Xgiven1']=z[3]-z[1]
                    t['local_minus_cross']=.5*(z[0]+z[3]-z[2]-z[1])
                    local[view]=t
                    if view=='new'and (~paired).any():
                        for term in ['grand','blank','full','grand_minus_blank']:
                            series.setdefault(('unpaired',term),{})[k]=t[term]
                for view in ('new','swap'):
                    for term,val in local[view].items():
                        series.setdefault((view,term),{})[k]=val
                for term in local['swap']:
                    series.setdefault(('swap_minus_new',term),{})[k]=local['swap'][term]-local['new'][term]
            for (view,term),data in series.items():
                record=dict(**fields,step=step,view=view,term=term)
                a=np.stack([data[k]for k in keys],1)
                mask=~paired if view=='unpaired'else paired
                b=a[mask];per=[]
                assert b.size
                for g in sorted(set(tag[mask])):
                    msk=tag==g
                    z=a[msk].mean(0);per.append(z)
                    byservice.append(dict(**record,service=g,count=int(msk.sum()),**dict(zip(keys,z))))
                for name,y in [('request',b.mean(0)),('service',np.mean(per,0))]:
                    effects.append(dict(**record,weight=name,count=len(b),**dict(zip(keys,y))))
    mean=list(grouped(effects,['model','ds','view','step','weight','term'],keys,True))
    for name,vals in [('means',mean),('costs',costs),('services',byservice),('effects',effects),('runs',runs)]:
        save(directory/(name+'.csv'),vals)
    for d in mean:
        if d['weight']=='request'and d['step']==N and (d['view']=='new'or d['term']in ('X','K','both','grand','grand_minus_blank')):
            print(d['ds'],d['view'],d['term'],*(round(d[k]*100,2)for k in ('ordinary','F','R','all5','F_min','F_max')))
    print('checked service',len(costs),len(byservice))
if __name__=='__main__':collect()

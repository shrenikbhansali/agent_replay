"""Measure age within request, fixing both the complete training multiset and benchmark."""
from cl_calendar import *
from cl_delta_report import save,grouped,endpoint,DEST
from cl_factor_report import summaries
from cl_address import load,find
import argparse
def collect(model='olmo1',seeds=SEEDS,sets=DSETS,backs=BACKS):
    directory=DEST/('calendar_'+model)
    runs=[];contrast=[];units=[];cost=[];detail=[]
    def put(raw,vars,fields,gids,kind):
        n=np.stack([raw[k]for k in vars],1)
        cell=np.array([n[gids==gid].mean(0)for gid in sorted(set(gids))])
        assert cell.shape==(G,len(vars))
        for w,vector in [('request',n.mean(0)),('service',cell.mean(0))]:
            contrast.append(dict(**fields,term=kind,weight=w,**dict(zip(vars,vector))))
        for g,z in zip(sorted(set(gids)),cell):
            units.append(dict(**fields,term=kind,group=g,**dict(zip(vars,z))))
    for ds,s in product(sets,seeds):
        link=find(ds,model,s)
        warm=load(link/'complete.json')
        groups,timeline=plan=base(ds,s)
        first=index(ds,s,'test')
        z0,y0,ids0=endpoint(link,'new')
        gid=np.array([first[k][0]for k in ids0])
        keep=np.isin(gid,groups);which=gid[keep]
        t0=summaries(y0,z0)
        keys=list(t0)
        filters=np.array([[groups.index(v)for v in which]==np.array(row)[:,None] for row in ORDERS])
        assert filters.shape==(4,4,len(which))
        assert np.all(filters.sum(0)==1) and np.all(filters.sum(1)==1)
        for back in backs:
            f=dict(ds=ds,seed=s,model=model,back=back)
            audit=[]
            measures={v:np.full((5,5,len(which)),np.nan)for v in keys}
            for u in SCHEDULES:
                p,=ROOT.glob(f'runs/calendar_{ds}_{model}_{s}_{back}_{u}_*/complete.json')
                d=load(p);path=p.parent
                assert d['parent']==link.name and d['parent_hash']==sha(link/'complete.json')
                assert d['adapter']==sha(path/'adapter/adapter_model.safetensors')
                assert d['test']==warm['test']
                rows,info=make(ds,s,back,u,plan)
                assert d['train']['fp']==fp(rows)and all(d[k]==v for k,v in info.items())
                audit.append((d['multiset'],d['train']['tokens']))
                cost.append(dict(**f,assignment=u,job=path.name,multiset=d['multiset'],train_s=d['train_s'],
                           total_s=d['total_s'],reload=d['reload'],**d['counts']))
                for time,c in product(range(5),COHORTS):
                    z,y,ids=endpoint(path if time else link,c,time*P if time else N)
                    a=summaries(y,z)
                    jj=keep if c=='new'else np.ones(len(y),bool)
                    runs.append(dict(**f,assignment=u,time=time,cohort=c,**{k:r[jj].mean()for k,r in a.items()}))
                    if c!='new':continue
                    assert np.array_equal(y,y0) and np.array_equal(ids,ids0)
                    for k in keys:measures[k][u,time]=a[k][keep]
                    for j,g in enumerate(groups):
                        loc=gid==g
                        age=time-1-ORDERS[u].index(j) if u<4 else 100
                        detail.append(dict(**f,assignment=u,service=g,position=j,time=time,age=age,n=int(loc.sum()),
                                          **{k:r[loc].mean()for k,r in a.items()}))
            assert len(set(audit))==1
            saved=defaultdict(dict)
            # For each request there is a single schedule activating it in each of the four phases.
            pick=filters.argmax(0)
            row=np.arange(len(which))
            for key,z in measures.items():
                assert np.isfinite(z).all()
                order=z[pick[:,None,:],np.arange(5)[None,:,None],row[None,None,:]]
                assert order.shape==(4,5,len(which))
                assert np.all(order[:,0]==t0[key][keep]) and np.allclose(order[:,4].sum(0),z[:4,-1].sum(0),atol=1e-7)
                terms={'warm':z[0,0],'blocked':order[:,-1].mean(0),'spread':z[4,-1]}
                for j in range(4):
                    terms['age'+str(j)]=order[3-j,-1]
                    terms['own'+str(j+1)]=order[j,j+1]
                    terms['end_minus_own'+str(j+1)]=order[j,-1]-order[j,j+1]
                    for k in range(5):terms[f'slot{j+1}_time{k}']=order[j,k]
                terms['age3_minus_age0']=terms['age3']-terms['age0']
                terms['spread_minus_blocked']=terms['spread']-terms['blocked']
                for j in range(4):
                    terms['spread_minus_age'+str(j)]=terms['spread']-terms['age'+str(j)]
                for label,v in terms.items():saved[label][key]=v
            for k,v in saved.items():put(v,keys,f,which,k)
            final=[v for v in detail if all(v[k]==a for k,a in f.items())and v['time']==4]
            low=np.array([[min(v[m]for v in final if v['assignment']==j)for m in keys]for j in SCHEDULES])
            for k,r in [('worst_blocked',low[:4].mean(0)),('worst_spread',low[4]),('worst_gain',low[4]-low[:4].mean(0))]:
                contrast.append(dict(**f,term=k,weight='worst',**dict(zip(keys,r))))
    if len(backs)==2:
        pair=[]
        for r in contrast:
            if r['back']!='other':continue
            t,=[v for v in contrast if v['back']=='silent'and all(v[k]==r[k]for k in ['ds','seed','term','weight'])]
            pair.append(dict(r,back='other_minus_silent',**{k:r[k]-t[k]for k in keys}))
        contrast+=pair
    avg=list(grouped(contrast,['ds','model','back','term','weight'],keys,True))
    for k,v in [('runs',runs),('effects',contrast),('means',avg),('units',units),('detail',detail),('cost',cost)]:
        save(directory/(k+'.csv'),v)
    for r in avg:
        if r['weight']in ('request','worst') and r['term'] in ['warm','age0','age1','age2','age3','age3_minus_age0','blocked','spread','spread_minus_blocked','end_minus_own1','worst_gain']:
            print(r['ds'],r['back'],r['term'],*(round(100*r[k],1)for k in ('ordinary','F','R','all5','F_min','F_max')))
    print('checked',len(cost),len(detail))
if __name__=='__main__':collect()

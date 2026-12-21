"""Validate nested sparse doses, stratify by topic presence within each dose."""
from cl_sparse import *
from cl_delta_report import save,grouped,endpoint,DEST
from cl_factor_report import summaries
from cl_address import load,find
from itertools import product
def collect(model='olmo1',dsets=DSETS,seeds=SEEDS):
    directory=DEST/('sparse_'+model)
    pairs=[];cost=[];scores=[];units=[]
    for ds,s in product(dsets,seeds):
        base=find(ds,model,s);parent=load(base/'complete.json')
        fields=dict(ds=ds,model=model,seed=s)
        prepared=book(ds,s)
        tests={c:{x[0]:x[2]['labels'][x[3]]for x in data(ds,s,c,'test')}for c in COHORTS}
        dnames={'warm':base,'blank':find(ds,model,s,'empty',B),0:find(ds,model,s,'other',B)}
        seen={};probes={};res={}
        for n in DOSES:
            p,=ROOT.glob(f'runs/sparse_{ds}_{model}_{s}_{n}_*/complete.json')
            d=load(p);path=p.parent
            assert d['parent']==base.name and d['parent_hash']==sha(base/'complete.json')
            assert d['adapter']==sha(path/'adapter/adapter_model.safetensors')
            assert d['test']==parent['test']
            rows,info=assign(ds,s,n,prepared)
            assert fp(rows)==d['train']['fp']
            assert all(d[k]==v for k,v in info.items() if k!='received')
            assert sum(info['used'].values())==abs(n)
            seen[n]=set(info['used'])
            dnames[n]=path
            cost.append(dict(**fields,dose=n,job=path.name,train_s=d['train_s'],total_s=d['total_s'],
                      topics=len(seen[n]),services=len(info['received']),reload=d['reload'],**d['counts']))
        for n,path in dnames.items():
            for i,c in product([N//2,N],COHORTS):
                z,y,u=endpoint(path,c,i)
                if c in probes:
                    assert np.array_equal(probes[c][0],y) and np.array_equal(probes[c][1],u)
                else:
                    probes[c]=y,u,np.array([tests[c][j]for j in u])
                h=summaries(y,z)
                keys=list(h)
                scores.append(dict(**fields,dose=n,step=i,cohort=c,**{k:v.mean()for k,v in h.items()}))
                res[n,i,c]=h
        for n,c in product(DOSES+[0],COHORTS):
            unit=probes[c][2]
            strata={'all':np.ones(len(unit),bool)}
            if n and c=='new':
                hit=np.isin(unit,list(seen[n]))
                for key,b in [('exposed',hit),('absent',~hit)]:
                    if b.any():strata[key]=b
            arm=res[n,N,c]
            for name,mask in strata.items():
                f=dict(**fields,dose=n,cohort=c,scope=name,count=int(mask.sum()),topics=len(set(unit[mask])))
                units.append(dict(**f,**{k:v[mask].mean()for k,v in arm.items()}))
                for u in (0,'blank',2304,'warm')+((-n,) if n in (64,256)else ()):
                    target=res[u,N,c]
                    if n==u:continue
                    d={k:(v[mask]-target[k][mask]).mean()for k,v in arm.items()}
                    pairs.append(dict(**f,reference=u,**d))
    for x in pairs:x['reference']=str(x['reference'])
    for x in scores:x['dose']=str(x['dose'])
    cols=['ds','model','cohort','scope','dose']
    means=list(grouped(units,cols,['count','topics']+keys,True))
    contrasts=list(grouped(pairs,cols+['reference'],['count','topics']+keys,True))
    for n,rows in [('means',means),('runs',scores),('costs',cost),('paired',pairs),('strata',units),('contrasts',contrasts)]:
        save(directory/f'{n}.csv',rows)
    for d in means:
        if d['cohort']=='new'and d['scope']=='all':print(d['ds'],d['dose'],*(round(100*d[k],1)for k in ('ordinary','F','R','all5','F_min','F_max')))
    for d in contrasts:
        if d['cohort']=='new'and((d['dose']==64 and d['reference']=='0')or(d['dose']in(16,256)and d['scope']=='all' and d['reference']in ('blank','-256'))):
            print(d['ds'],d['scope'],d['dose'],d['reference'],d['n_runs'],d['count_min'],*(round(100*d[k],1)for k in ('ordinary','F','R','all5','F_min','F_max')))
    print('validated',len(cost))
if __name__=='__main__':collect()

"""Compare two ID interventions after regrouping CLINC. Recompute original natural subsets."""
import cl_scramble as cs
from cl_service import *
from cl_factor_report import summaries,stat
from cl_delta_report import save,grouped,endpoint,DEST
from cl_address import load,find
def collect(m='olmo1',ds='clinc'):
    directory=DEST/('scramble_'+m)
    pairs=[];cost=[];raw=[];units=[]
    for s in SEEDS:
        f=dict(ds=ds,model=m,seed=s)
        base0=find(ds,m,s)
        d=load(base0/'complete.json')
        positions=side(ds,s)
        per={};sample=None
        for mode in ('service','scramble'):
            test=dict(new=probes(ds,s,'new'),swap=swapped(ds,s)) if mode=='service'else cs.variants(ds,s)
            stats={name:fp(rows)for name,rows in test.items()}
            setup=base(ds,s)if mode=='service'else cs.base(ds,s)
            mapping=index(ds,s,'test')if mode=='service'else cs.index(ds,s,'test')
            oldcost=[];values={}
            for a in range(4):
                p,=ROOT.glob(f'runs/{mode}_{ds}_{m}_{s}_{a}_*/complete.json')
                log=load(p);path=p.parent
                assert log['parent']==base0.name and log['parent_hash']==sha(base0/'complete.json')
                assert log['adapter']==sha(path/'adapter/adapter_model.safetensors')
                assert all(log['test'][k]['fp']==r for k,r in stats.items())
                assert log['test']['old']==d['test']['old']
                rows,info=histories(ds,s,a,setup)
                assert log['train']['fp']==fp(rows)
                assert all(log[k]==v for k,v in json.loads(json.dumps(info)).items())
                cost.append(dict(**f,mode=mode,job=path.name,arm=a,memos=log['memos'],train_s=log['train_s'],
                                  total_s=log['total_s'],reload=log['reload'],**log['counts']))
                oldcost.append((log['train']['tokens'],log['boardhash']))
                for k in ['old',*test]:
                    z,y,u=endpoint(path,k)
                    metrics=summaries(y,z);keys=list(metrics)
                    raw.append(dict(**f,mode=mode,arm=a,test=k,**{h:v.mean()for h,v in metrics.items()}))
                    if k=='old':continue
                    g=np.array([mapping[x][0]for x in u])
                    mask=np.isin(g,list(positions))
                    if sample is None:sample=y[mask],u[mask]
                    assert np.array_equal(y[mask],sample[0])and np.array_equal(u[mask],sample[1])
                    sid=np.array([positions[j]for j in g[mask]])
                    r=np.where(sid==1,a,3-a)
                    scores=values.setdefault(k,{t:np.full((4,len(r)),np.nan)for t in metrics})
                    for t,v in metrics.items():
                        assert np.isnan(scores[t][r,np.arange(len(r))]).all()
                        scores[t][r,np.arange(len(r))]=v[mask]
            assert oldcost[:2]==oldcost[2:]
            for k,scores in values.items():
                design={}
                for t,x in scores.items():
                    assert np.isfinite(x).all()
                    for term,v in stat(x).items():design.setdefault(term,{})[t]=v
                per[k]=design
        for src,dst in [('new','swap'),('header','header_opp'),('local','local_opp')]:
            per[src+'_shift']={label:{k:per[dst][label][k]-v for k,v in metrics.items()}for label,metrics in per[src].items()}
        for nm in ('header','local'):
            per[nm+'_vs_old']={label:{k:per[nm+'_shift'][label][k]-v for k,v in vals.items()}for label,vals in per['new_shift'].items()}
        group=index(ds,s,'test')
        ids=np.array([group[u][0]for u in sample[1]])
        for k,design in per.items():
            for term,z in design.items():
                record=dict(**f,control=k,term=term)
                pairs.append(dict(**record,**{t:v.mean()for t,v in z.items()}))
                for i in sorted(set(ids)):
                    units.append(dict(**record,original_group=i,n=int((ids==i).sum()),**{t:v[ids==i].mean()for t,v in z.items()}))
    avg=list(grouped(pairs,['ds','model','control','term'],keys,True))
    for k,x in [('runs',raw),('effects',pairs),('means',avg),('units',units),('costs',cost)]:
        save(directory/(k+'.csv'),x)
    for r in avg:
        if r['term']in ('X','both','KxX'):
            print(r['control'],r['term'],*(round(100*r[t],1)for t in ['ordinary','F','R','all5','F_min','F_max']))
    print('checked',len(cost))
if __name__=='__main__':collect()

"""Training and paired behavioral audit for the catalog study. No test fitted coefficients."""
from cl_catalog_cache import *
from cl_delta import indicators,COHORTS
from cl_delta_report import endpoint,save,DEST,grouped
from cl_address import find
from cl_catalog_score import study
import argparse

def collect(m='olmo1',dsets=DSETS,seeds=SEEDS,arms=CAT):
    study(m,seeds,dsets,create=False,save_all=False)
    out=DEST/('catalog_'+m)
    costs=[];runs=[];pairs=[]
    for ds,s in product(dsets,seeds):
        fields=dict(ds=ds,model=m,seed=s)
        prev,d=archive(ds,m,s)
        base=find(ds,m,s)
        source=load(base/'complete.json')
        assert d['parent']==base.name
        paths={}
        board={}
        for a in arms:
            p,=ROOT.glob(f'runs/catalog_{ds}_{m}_{s}_{a}_*/complete.json')
            z=load(p);path=p.parent
            assert z['teacher']==prev.name and z['teacher_hash']==sha(prev/'complete.json')
            assert z['parent']==base.name and z['parent_hash']==sha(base/'complete.json')
            assert z['adapter']==sha(path/'adapter/adapter_model.safetensors')
            assert z['test']==source['test']and z['counts']['steps']==N
            src,record,h,data,goal=get_rows(ds,m,s,a)
            assert (fp(h),fp(data))==(z['observed'],z['read'])
            batch=[];soft=[]
            for step in range(N):
                h0=step*(B+REPLAY);q=step*AUG
                selection=h[h0:h0+B+REPLAY]
                batch+=selection
                soft.extend(np.eye(3)[[x[1]for x in selection]])
                for j,x in enumerate(data[q:q+AUG],q):
                    batch.append((x['text'],-1,h[x['index']][2],'live','synthetic'));soft.append(goal[j])
            assert fp(np.array(soft).tolist())==z['soft'] and fp(batch)==z['train']['fp']
            board[a]=z['train']
            costs.append(dict(**fields,method=a,job=path.name,train_s=z['train_s'],total_s=z['total_s'],peak=z['peak_mib'],
                              reload=z['reload'],**z['counts']))
            paths[a]=path
        assert len({fp(board[k])for k in ('consistent','soft','anchor','usual','oracle')if k in arms})==1
        for k in ['soft','anchor','transfer','cyclic','oracle','filter','harddiff']:
            q,=ROOT.glob(f'runs/transport_{ds}_{m}_{s}_{k}_*/complete.json')
            paths['random_'+k]=q.parent
        paths.update(warm=base)
        for v in ['other','mixed','empty','confirm']:
            paths[v]=find(ds,m,s,v,2)
        for c,step in product(COHORTS,(N//2,N)):
            vals={};ref=None
            for k,path in paths.items():
                scores,y,ids=endpoint(path,c,N if path==base else step)
                if ref is None:ref=(y,ids)
                assert np.array_equal(ref[0],y) and np.array_equal(ref[1],ids)
                vi=indicators(scores,y);vals[k]=vi;metrics=list(vi)
                runs.append(dict(**fields,method=k,cohort=c,step=step,**{h:v.mean()for h,v in vi.items()}))
            for k,other in product(arms,vals):
                if k==other:continue
                z=dict(**fields,cohort=c,step=step,method=k,other=other)
                for key in metrics:
                    a=vals[k][key];b=vals[other][key]
                    win=(a&~b).sum();lose=(~a&b).sum()
                    z[key]=(win-lose)/len(a)
                    z[key+'_win']=win;z[key+'_loss']=lose
                pairs.append(z)
    labels=['ds','model','method','cohort','step']
    means=list(grouped(runs,labels,metrics,True));diff=list(grouped(pairs,labels+['other'],metrics,True))
    for k,values in [('runs',runs),('paired',pairs),('means',means),('diff',diff),('costs',costs)]:save(out/(k+'.csv'),values)
    for ds in dsets:
        print(ds,'D F R J old new')
        for k in paths:
            a=[next(r for r in means if r['ds']==ds and r['method']==k and r['cohort']==c and r['step']==N)for c in COHORTS]
            print('%16s'%k,*[round(100*v[h],1) for v in a for h in ('ordinary','F','R','all5')])
    print('checked',len(costs),len(pairs))
if __name__=='__main__':collect()

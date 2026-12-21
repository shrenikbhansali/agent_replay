"""Reconstruct the exact pair controls and validate raw results from study 140."""
from cl_pair_cache import *
from cl_delta import data,indicators
from cl_delta_report import save,grouped,endpoint,DEST
from cl_address import find
from cl_pair_check import audit
from itertools import product
import csv
def collect(m='olmo1',dsets=DSETS,seeds=SEEDS,arms=METHODS):
    folder=DEST/('pair_'+m)
    costs=[];runs=[];differences=[];topics=[];distillation=[]
    for ds,s in product(dsets,seeds):
        f=dict(ds=ds,seed=s,model=m)
        parent=find(ds,m,s)
        base=load(parent/'complete.json')
        saved,d=archive(ds,m,s)
        assert d['parent_hash']==sha(parent/'complete.json')
        h=context(ds,m,s)
        g=context(ds,m,s,True)
        sets={k:rows_for(g if k=='triple'else h,ds,s,k)for k in DISTINCT}
        check=audit(ds,m,s,h,sets,create=False)
        allrows=list(csv.DictReader(open(folder/'labels.csv')))
        for r in check:
            t,=[v for v in allrows if v['ds']==ds and int(v['seed'])==s and v['method']==r['method']]
            assert all(str(t[k])==str(v)for k,v in r.items())
        t,=ROOT.glob(f'runs/pairteach_{ds}_{m}_{s}_*/complete.json')
        meta=load(t);a=sets['pair']
        assert meta['rows']==fp(a) and meta['parent_hash']==sha(parent/'complete.json')
        with np.load(t.parent/'obs.npz')as u:aux=aux_targets(a,dict(u))
        with np.load(t.parent/'target.npz')as v:assert all(np.array_equal(aux[k],v[k])for k in aux)
        with np.load(folder/f'oracle_{ds}_{s}.npz')as v:y=v['y']
        j=np.array([x['y']for x in a])
        mask=np.array([x['role']=='live'for x in a])
        for k,prob in aux.items():
            arg=prob.argmax(1)
            distillation.append(dict(**f,method=k,accuracy=(arg==y).mean(),live=(arg[mask]==y[mask]).mean(),
                                      changed=(arg[y!=j]==y[y!=j]).mean(),review=(arg[~mask]==y[~mask]).mean(),mass=prob[np.arange(len(a)),y].mean()))
        paths=dict(warm=parent,blank=find(ds,m,s,'empty',B),other=find(ds,m,s,'other',B))
        for k in arms:
            q,=ROOT.glob(f'runs/pair_{ds}_{m}_{s}_{k}_*/complete.json')
            info=load(q);path=q.parent
            assert info['parent_hash']==sha(parent/'complete.json') and info['test']==base['test']
            assert all(sha(path/'code'/key)==v for key,v in load(path/'hashes.json').items())
            assert info['adapter']==sha(path/'adapter/adapter_model.safetensors')and info['curve']==sha(path/'curve.npy')
            assert info['counts']['steps']==N
            if k!='mixed':assert info['origin_hash']==sha(saved/'complete.json')
            tr,goal,extras=materialize(ds,m,s,k,g if k=='triple'else h)
            assert info['extra']==extras and info['train']['fp']==fp(tr)and info['targets']==fp(goal.tolist())
            paths[k]=path
            costs.append(dict(**f,method=k,job=path.name,train_s=info['train_s'],total_s=info['total_s'],peak=info['peak_mib'],
                              reload=info['reload'],**info['counts']))
        if 'soft'in arms:
            shared=[load(paths[k]/'complete.json')for k in ('pair','default','soft','anchor','oracle')if k in arms]
            assert len({v['train']['fp']for v in shared})==1
        for c in COHORTS:
            ix={row[0]:(row[2]['group'],row[2]['labels'][row[3]])for row in data(ds,s,c,'test')}
            reference=None
            for step in (N//2,N):
                metrics={}
                for k,path in paths.items():
                    logits,y,ids=endpoint(path,c,N if k=='warm'else step)
                    if reference is None:reference=(y,ids)
                    assert np.array_equal(y,reference[0])and np.array_equal(ids,reference[1])
                    metrics[k]=indicators(logits,y)
                keys=list(metrics['warm'])
                labels=np.array([ix[x][1] for x in ids])
                service={v[1]:v[0]for v in ix.values()}
                for k,scores in metrics.items():
                    row=dict(**f,cohort=c,step=step,method=k)
                    runs.append(dict(**row,**{u:v.mean()for u,v in scores.items()}))
                    if step==N:
                        for label in sorted(set(labels)):
                            ok=labels==label
                            topics.append(dict(**row,topic=label,service=service[label],n=ok.sum(),**{u:v[ok].mean()for u,v in scores.items()}))
                    if k not in ('pair','mixed','overlap','own','triple','oracle','truekey'):continue
                    for v,other in metrics.items():
                        if v==k:continue
                        comp=dict(**row,base=v)
                        for u in keys:
                            a=scores[u];b=other[u]
                            won=int((a&~b).sum());lost=int((b&~a).sum())
                            comp[u]=(won-lost)/len(a);comp[u+'_win']=won;comp[u+'_loss']=lost
                        differences.append(comp)
    cols=['ds','model','method','cohort','step']
    means=list(grouped(runs,cols,keys,True))
    delta=list(grouped(differences,cols+['base'],keys,True))
    for k,v in [('costs',costs),('runs',runs),('paired',differences),('means',means),('diff',delta),('topics',topics),('distill',distillation)]:
        save(folder/(k+'.csv'),v)
    for ds in dsets:
        print(ds,'A D/F/J then B D/F/R/J')
        for k in paths:
            u,v=[next(r for r in means if r['ds']==ds and r['method']==k and r['step']==N and r['cohort']==c)for c in COHORTS]
            print(k,*[round(100*x[h],1)for x in (u,v)for h in ('ordinary','F','R','all5')if x is v or h!='R'])
    print('checked',len(costs),len(topics))
if __name__=='__main__':collect()

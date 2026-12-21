"""Compare online rehearsal on joint outcomes. Preserve the independent label audit."""
from cl_online import *
from cl_calendar import base,seq,P,G
from cl_service import index
from cl_delta import DSETS,SEEDS,ROOT,COHORTS,sha
from cl_delta_report import save,grouped,endpoint,DEST
from cl_factor_report import summaries
from cl_address import load,find
from itertools import product
import csv,argparse, numpy as np

def audit_results():
    return {(a['ds'],int(a['seed']),int(a['sched']),a['method']):a for a in csv.DictReader(open(DEST/'online_check.csv'))}
def read(ds,s,model,u,m,plan,link,audit):
    prefix=(f'calendar_{ds}_{model}_{s}_other_{u}'if m in ('blocked','spread')else f'online_{ds}_{model}_{s}_{u}_{m}')
    f,=ROOT.glob(f'runs/{prefix}_*/complete.json')
    path=f.parent;d=load(f)
    assert (d['parent'],d['parent_hash'])==(link.name,sha(link/'complete.json'))
    assert d['test']==load(link/'complete.json')['test']
    assert sha(path/'adapter/adapter_model.safetensors')==d['adapter'] and d['counts']['steps']==N
    assert sha(path/'curve.npy')==d['curve']and np.isfinite(np.load(path/'curve.npy')).all()
    assert all(sha(path/'code'/n)==v for n,v in load(path/'hashes.json').items())
    assert d['train']['tokens']==d['counts']['train'] and d['reload']<=.3
    if m in ARMS:
        a=audit[ds,s,u,m]
        assert a['hash']==d['train']['fp'] and a['evidence']==d['evidence']
        assert d['eligible']==[int(a['q'+str(i)])for i in range(1,5)]
        assert d['method']==m and d['schedule']==u
        ref,=ROOT.glob(f'runs/calendar_{ds}_{model}_{s}_other_{u}_*/complete.json')
        assert d['original']==load(ref)['train']['fp']
        assert d['train']['rows']==N*(2*B+EXTRA)
    else:
        rows,info=make(ds,s,'other',u,plan)
        assert d['train']['fp']==fp(rows)and all(d[k]==v for k,v in info.items())
    return path,d

def collect(model='olmo1',sets=DSETS,seeds=SEEDS,arms=ARMS,folder='online'):
    out=DEST/(folder+'_'+model)
    runs=[];detail=[];profile=[];cost=[];audit=audit_results()
    for ds,s in product(sets,seeds):
        link=find(ds,model,s);groups,tl=plan=base(ds,s)
        first=index(ds,s,'test')
        reference={k:endpoint(link,k)for k in COHORTS}
        gids=np.array([first[k][0]for k in reference['new'][2]])
        take=np.isin(gids,groups);pos=np.array([groups.index(v)for v in gids[take]])
        keys=list(summaries(reference['new'][1],reference['new'][0]))
        fields=dict(ds=ds,model=model,seed=s)
        for method in ('blocked','spread',*arms):
            f=dict(**fields,method=method)
            numbers=[]
            for u in ([4]if method=='spread'else BLOCKED):
                path,d=read(ds,s,model,u,method,plan,link,audit)
                info=dict(**f,sched=u)
                cost.append(dict(**info,job=path.name,train_s=d['train_s'],elapsed=d['total_s'],peak=d['peak_mib'],
                          reload=d['reload'],rows=d['train']['rows'],**d['counts']))
                for t,c in product(range(1,5),COHORTS):
                    z,y,ix=endpoint(path,c,t*P)
                    assert np.array_equal(y,reference[c][1])and np.array_equal(ix,reference[c][2])
                    v=summaries(y,z)
                    allrows=np.stack([v[k]for k in keys],1)
                    vals=allrows[take]if c=='new'else allrows
                    q=dict(**info,time=t,cohort=c)
                    runs.append(dict(**q,**dict(zip(keys,vals.mean(0)))))
                    numbers.append(dict(**q,term='request',**dict(zip(keys,vals.mean(0)))))
                    if c!='new':continue
                    tab=[]
                    for j,g in enumerate(groups):
                        a=t-1-ORDERS[u].index(j)if u!=4 else ''
                        n=(pos==j).sum();w=vals[pos==j].mean(0)
                        detail.append(dict(**q,service=g,age=a,n=n,**dict(zip(keys,w))))
                        tab.append(w)
                    for label,v in [('service',np.mean(tab,0)),('worst',np.min(tab,0))]:
                        numbers.append(dict(**q,term=label,**dict(zip(keys,v))))
                    if u!=4:
                        for j in range(4):
                            n=pos==ORDERS[u][j]
                            weight=4*n.sum()/len(pos)
                            numbers.append(dict(**q,term='slot'+str(j+1),**dict(zip(keys,weight*vals[n].mean(0)))))
            scores=list(grouped(numbers,['ds','model','seed','method','cohort','time','term'],keys))
            for v in scores:
                assert v['n_runs']==(1 if method=='spread'else 4)
                if v['term']=='slot1':
                    assert 1<=v['time']<=4
                    alt,=[x for x in scores if x['time']==v['time']and x['term']=='slot4']
                    if v['time']==4:profile.append(dict(v,term='first_minus_last',**{k:v[k]-alt[k] for k in keys}))
                    else:
                        end,=[x for x in scores if x['time']==4 and x['term']=='slot1']
                        profile.append(dict(v,term='first_final_minus_now',**{k:end[k]-v[k] for k in keys}))
            profile+=scores
    diffs=[]
    for r in profile:
        if r['method']!='entailed':continue
        for v in profile:
            if v['method']==r['method']or any(r[t]!=v[t]for t in ('ds','seed','model','term','time','cohort')):continue
            diffs.append(dict(r,base=v['method'],**{k:r[k]-v[k]for k in keys}))
    cols=['ds','model','method','cohort','time','term']
    avg=list(grouped(profile,cols,keys,True))
    delta=list(grouped(diffs,cols+['base'],keys,True))
    for t,v in [('runs',runs),('means',avg),('effects',profile),('detail',detail),('cost',cost),('paired',diffs),('diff',delta)]:
        save(out/(t+'.csv'),v)
    for r in avg:
        if r['time']==4 and r['term']=='request'and r['cohort']=='new':
            more={(v['cohort'],v['term']):v for v in avg if v['time']==4 and v['ds']==r['ds']and v['method']==r['method']}
            a=[r[k]for k in ('ordinary','F','R','all5')]+[more['new','worst']['F'],more['old','request']['all5'],
                 more.get(('new','first_minus_last'),{}).get('F',np.nan)]
            print(r['ds'],r['method'],*(round(v*100,1)for v in a))
    print('verified',len(cost),'jobs',len(detail),'service readouts')
if __name__=='__main__':collect()

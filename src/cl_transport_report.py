"""Per-stream and request-paired comparisons for single-pass prospective distillation."""
from cl_transport import *
from cl_delta import indicators,COHORTS
from cl_delta_report import save,DEST,grouped,endpoint
from cl_transport_score import parent,validate
from cl_anchor_score import extra,NEW_ARMS
from cl_address import load,find
import argparse

def collect(m,seeds=SEEDS,dsets=DSETS,arms=ARMS):
    directory=DEST/(('anchor_'if 'anchor'in arms else'transport_')+m)
    raw=[];pairs=[];cost=[];fidelity=[];teacher=[]
    for ds in dsets:
        for s in seeds:
            small=dict(ds=ds,model=m,seed=s)
            prev,d=parent(ds,m,s)
            a=validate(ds,m,s)
            fidelity+=a
            for k,v in d['queries'].items():
                teacher.append(dict(**small,job=prev.name,query=k,rows=v['rows'],tokens=v['tokens'],seconds=v['seconds']))
            common=None;vals={};logs={}
            p0=load(find(ds,m,s)/'complete.json')
            for arm in arms:
                paths=list(ROOT.glob(f'runs/transport_{ds}_{m}_{s}_{arm}_*/complete.json'))
                assert len(paths)==1
                p=paths[0].parent
                z=load(paths[0])
                assert z['observed']==d['log'] and z['read']==d['board']
                readprev=extra(ds,m,s)[0]if arm in NEW_ARMS else prev
                assert z['teacher_hash']==sha(readprev/'complete.json')and z['parent_hash']==d['parent_hash']
                assert z['adapter']==sha(p/'adapter/adapter_model.safetensors')
                if common is None:common=z['train']
                assert z['train']==common
                assert z['test']==p0['test']
                assert z['counts']['steps']==N
                cost.append(dict(**small,arm=arm,job=p.name,train_s=z['train_s'],total_s=z['total_s'],reload=z['reload'],
                    checkpoint=d['parent'],teacher=readprev.name,peak_mib=z['peak_mib'],**z['counts']))
                logs[arm]=p
            for n,r in [('warm',0),('other',2),('empty',2),('mixed',2),('confirm',2),('other',16),('empty',16),('half',2),('suffix',2)]:
                namespace='retain'if n=='half'else'bind'if n=='suffix'else'delta'
                if n in ('half','suffix')and m!='olmo1':continue
                path=find(ds,m,s,n,r,prefix=namespace)
                assert all(load(path/'complete.json')['test'][c]['fp']==p0['test'][c]['fp']for c in COHORTS)
                logs[n+str(r)]=path
            for c in COHORTS:
                for step in [N//2,N]:
                    compared={}
                    for name,path in logs.items():
                        # Use the same initial parent at all possible lengths of second stage.
                        z,y,ids=endpoint(path,c,N if name=='warm0'else step)
                        if step not in vals:vals[step]={}
                        if c not in vals[step]:vals[step][c]=(y,ids)
                        assert np.array_equal(y,vals[step][c][0]) and np.array_equal(ids,vals[step][c][1])
                        result=indicators(z,y);ks=list(result)
                        compared[name]=result
                        raw.append(dict(**small,arm=name,cohort=c,step=step,**{k:float(v.mean())for k,v in result.items()}))
                    for n in arms:
                        for k,b in compared.items():
                            if k==n:continue
                            rec=dict(**small,arm=n,control=k,cohort=c,step=step)
                            for field,u in compared[n].items():
                                win=int((u&~b[field]).sum());lose=int((~u&b[field]).sum())
                                rec[field+'_win']=win;rec[field+'_loss']=lose
                                rec[field]=(win-lose)/len(u)
                            pairs.append(rec)
    unit=['ds','model','cohort','step','arm']
    avg=list(grouped(raw,unit,ks,True));dif=list(grouped(pairs,unit+['control'],ks,True))
    fidelity_avg=list(grouped(fidelity,['ds','model','scope','method'],['n','mass','accuracy','changes','qmass','cmass','test_tv','fit_tv','test_accuracy','projected','brier'],True))
    for k,v in [('runs',raw),('paired',pairs),('means',avg),('diff',dif),('costs',cost),('fidelity',fidelity),('teacher',teacher),('fidelity_means',fidelity_avg)]:
        save(directory/(k+'.csv'),v)
    for ds in dsets:
        print(ds,'ordinary F R all5 old then new')
        for name in sorted(logs):
            x=[v for v in avg if v['ds']==ds and v['step']==N and v['arm']==name]
            print('%10s'%name,*[' '.join('%5.1f'%(v[k]*100)for k in ('ordinary','F','R','all5'))for v in x[::-1]])
    print('checked',len(cost),len(pairs))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',default='olmo1')
    p.add_argument('--extend',action='store_true');args=p.parse_args()
    collect(args.model,arms=ARMS+NEW_ARMS if args.extend else ARMS)

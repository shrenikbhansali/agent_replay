"""Re-score free generations independently. Explicitly distinguish pre-acquisition and terminal loss."""
from cl_directory_score import *
from cl_delta_report import save,grouped,DEST
from cl_address import load
from pathlib import Path
import argparse
ALL=('key_match',*SCORES)
def locate(m,s,k):
    f,=ROOT.glob(f'runs/directory_{m}_{s}_{k}_*/complete.json')
    return f.parent
def collect(m='olmo1',seeds=SEEDS,branches=ARMS):
    output=DEST/('directory_'+m)
    costs=[];traces=[];profiles=[];effects=[];predictions=[]
    for s in seeds:
        cache={}
        parent=locate(m,s,'warm')
        for k in ('warm',*branches):
            path=locate(m,s,k)
            d=load(path/'complete.json')
            assert d['source']==DIGEST and d['population']==fp(population()) and d['seed']==s and d['arm']==k
            assert all(sha(path/'code'/f)==v for f,v in load(path/'hashes.json').items())
            if k!='warm':assert d['parent_sha']==sha(parent/'complete.json')
            for stage in ([1]if k=='warm'else [2,3]):
                memory=learned_lookup(s,stage,k)
                folder=path/str(stage)
                stats=d['history'][str(stage)]
                tr,b=stream(s,stage,k)
                assert stats['train']['fp']==fp(tr)and stats['train']['rows']==len(tr)
                assert stats['counts']['steps']==len(tr)//b and sha(folder/'curve.npy')==stats['curve']
                assert stats['adapter']==sha((folder if stage==2 else path)/'adapter'/'adapter_model.safetensors')
                ev=stats['eval']
                fields=dict(model=m,seed=s,arm=k,stage=stage)
                costs.append(dict(**fields,job=path.name,train_s=stats['train_s'],total_job_s=d['total_s'],reload=stats.get('reload',0),
                         peak_mib=stats['peak_mib'],trunc=sum(r['stats']['truncated']for r in ev.values()),
                         responses=sum(r['stats']['rows']for r in ev.values()),**stats['counts']))
                def decoded(label,queries):
                    f=folder/(label+'.json')
                    assert sha(f)==ev[label]['sha'] and fp(queries)==ev[label]['fp']
                    obj=load(f)
                    assert len(obj['words'])==len(obj['ids'])==len(queries)
                    assert all(0<len(v)<=48 for v in obj['ids'])
                    return obj['words']
                keys=decoded('keys',addresses())
                for t,next_t in which(stage):
                    code=tag(t,next_t)
                    rows=test(s,t,next_t)
                    assert fp(rows)==ev[code]['data']
                    outputs=decoded(code,[a['text']for a in rows])
                    assert report(rows,outputs,keys)==ev[code]['score']
                    for i,(r,y)in enumerate(zip(rows,outputs)):
                        predictions.append(dict(**fields,task=code,fact=r['fact'],style=r['style'],view=r['view'],output=y,reference=r['y'],
                                predicted_key=keys[i//10],correct=int(norm(y)==norm(r['y']))))
                    for row in items(rows,outputs,keys,memory):
                        f=dict(**fields,task=code,**row)
                        traces.append(f)
                        addr=(k,stage,code,row['style'],row['system'])
                        g=cache.setdefault(addr,{})
                        assert row['fact']not in g
                        g[row['fact']]=np.array([row[h]for h in ALL],int)
        def array(key):
            a=cache[key]
            assert list(a)==list(population())
            return np.array(list(a.values()))
        for key in cache:
            k,t,code,style,system=key
            v=array(key)
            f=dict(model=m,seed=s,arm=k,stage=t,task=code,style=style,system=system)
            profiles.append(dict(**f,**dict(zip(ALL,v.mean(0)))))
            if k=='warm':continue
            comparisons=[]
            if t==2 or code!='v34':
                comparisons.append(('warm',1,system))
            if t==3:comparisons.append((k,2,system))
            if system!='direct':comparisons.append((k,t,'direct'))
            if system=='direct':
                for alt in branches:
                    if alt!=k:comparisons.append((alt,t,'direct'))
            for a,when,handler in comparisons:
                loc=(a,when,code,style,handler)
                if loc not in cache:continue
                u=array(loc)
                for filt,keep in [('all',np.ones(len(v),bool)),('both_defaults',(v[:,1]&u[:,1])>0)]:
                    if not keep.any():continue
                    diff=v[keep]-u[keep]
                    vals=dict(**f,base=a,prior=when,base_system=handler,condition=filt,n=int(keep.sum()))
                    for col,h in enumerate(ALL):
                        vals[h]=float(diff[:,col].mean())
                        vals[h+'_wins']=int((diff[:,col]>0).sum());vals[h+'_losses']=int((diff[:,col]<0).sum())
                    effects.append(vals)
    pcols=['model','stage','task','style','system','arm']
    means=list(grouped(profiles,pcols,ALL,True))
    comparisons=list(grouped(effects,pcols+['base','prior','base_system','condition'],['n',*ALL],True))
    for name,obj in [('cost',costs),('items',traces),('raw',predictions),('runs',profiles),('means',means),('paired',effects),('diff',comparisons)]:
        if obj:save(output/(name+'.csv'),obj)
    for k in ('warm',*branches):
        print(k,'K D F R J edited and external J')
        for stage,code in ([(1,'v12'),(1,'v13'),(1,'v23')]if k=='warm'else[(2,'v23'),(2,'v34'),(3,'v34')]):
            a,b=[next(x for x in means if x['arm']==k and x['style']=='familiar'and x['stage']==stage and x['task']==code and x['system']==method)for method in ('direct','external')]
            print(stage,code,*[round(100*a[h],1)for h in ('key_match','D','F','R','J','edited')],round(100*b['J'],1))
    print('verified',len(costs),'phases',len(predictions),'answers',sum(v['responses']for v in costs),'generations',sum(v['trunc']for v in costs),'truncated')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='olmo1');a=p.parse_args()
    collect(a.model)


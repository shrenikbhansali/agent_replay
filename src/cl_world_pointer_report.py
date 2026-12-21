"""Independently check every selected string, raw greedy fallback, address and paired rule."""
from cl_world_pointer import *
from cl_world_report import locate,read,DEST,save,grouped
from cl_open_resolve import resolve
from cl_world_score import assess,macro,by_change,keys
import argparse

def collect(model='olmo1',seeds=SEEDS):
    dest=DEST/('wp_direct_'+model)
    costs=[];changes=[];items=[];states=[];diff=[];hist=[]
    for seed in seeds:
        choices={}
        prev=locate(model,seed,'direct',kind='wp')
        for c in COHORTS:
            rows=test(seed,c)
            output=[]
            for plan in ('warm','other'):
                path=locate(model,seed,'direct',plan)
                correct=read(path/'complete.json')['eval'][c]
                assert fp(rows)==correct['fp']
                f=path/('probe_'+c+'.json')
                assert sha(f)==correct['sha']
                output.append(read(f)['words'])
            base=resolve(rows,*output)
            choices[c]={a:base[a]for a in ('post','copy','copy_review','warm')}
            for plan in ('empty','mixed'):
                path=locate(model,seed,'direct',plan)
                f=path/('probe_'+c+'.json')
                assert sha(f)==read(path/'complete.json')['eval'][c]['sha']
                choices[c][plan]=read(f)['words']
        for arm in ('warm','suffix','all','continue'):
            path=locate(model,seed,'direct',arm,'wp')
            d=read(path/'complete.json')
            assert d['source']==SHA and d['split']==fp(split(seed))==fp(read(path/'split.json'))
            assert sha(path/('adapter/adapter_model.safetensors'if arm=='warm'else'updated.safetensors'))==d['adapter']
            assert d['counts']['steps']==W
            if arm!='warm':assert d['parent_sha']==sha(prev/'complete.json')
            assert d['train']['fp']==fp(stream(seed,'warm'if arm=='warm'else'other'))
            fields=dict(model=model,seed=seed,arm='ptr_'+arm)
            costs.append(dict(**fields,job=path.name,train_s=d['train_s'],total_s=d['total_s'],peak=d['peak_mib'],reload=d.get('reload',0),
                              target=d['train']['scored'],truncated=sum(d['eval'][c]['stats']['truncated']for c in COHORTS),
                              generated=sum(d['eval'][c]['stats']['generated']for c in COHORTS),**d['counts']))
            for c in COHORTS:
                rows=test(seed,c)
                v=d['eval'][c]
                assert v['fp']==fp(rows)
                q=path/('probe_'+c+'.json');g=path/('index_'+c+'.npy')
                assert sha(q)==v['sha'] and sha(g)==v['index']
                raw=read(q);z=np.load(g)
                assert np.array_equal(z[1::5],z[2::5])
                assert selected(rows,raw['default'],z)==raw['words']
                assert report(rows,raw['words'])==v['score']
                before=np.load(prev/g.name)
                x=int((z.argmax(-1)!=before.argmax(-1)).sum());y=float(abs(z-before).max())
                assert x==v.get('change',0)and y==v.get('delta',0.)
                changes.append(dict(**fields,cohort=c,changed=x,max_delta=y,**locality(rows,z)))
                name=fields['arm']
                choices[c][name]=raw['words']
                choices[c][name+'_guard']=selected(rows,raw['default'],z,True)
                choices[c][name+'_only']=raw['default']
        for c,methods in choices.items():
            rows=test(seed,c)
            u={}
            for name,pred in methods.items():
                fields=dict(model=model,seed=seed,arm=name,cohort=c)
                for mode in ('canonical','alias'):
                    z=assess(rows,pred,mode)
                    cols=keys(z)
                    for rec in by_change(z):items.append(dict(**fields,**rec))
                    for k,v in macro(z).items():
                        states.append(dict(**fields,split=k,mode=mode,**v))
                        u[name,k,mode]=v
            for (a,k,m),z in u.items():
                for b in ('warm','post','copy','copy_review','empty','mixed','ptr_all','ptr_warm','ptr_continue'):
                    if a==b:continue
                    diff.append(dict(model=model,seed=seed,arm=a,control=b,cohort=c,split=k,mode=m,
                                    **{c_:z[c_]-u[b,k,m][c_]for c_ in cols}))
    index=['model','cohort','split','mode','arm']
    means=list(grouped(states,index,cols,True))
    gap=list(grouped(diff,index+['control'],cols,True))
    for name,rows in [('means',means),('runs',states),('diff',gap),('paired',diff),('checks',changes),('revision',items),('costs',costs)]:
        save(dest/(name+'.csv'),rows)
    for v in means:
        if v['mode']=='canonical'and v['cohort']=='new'and not v['arm'].endswith(('_only','_guard')):
            print(v['split'],v['arm'],*(round(100*v[k],1)for k in ('ordinary','edited','F','R','all5')))
    print('valid',len(costs),'truncated',sum(x['truncated']for x in costs),
        'slot switches in suffix',sum(x['changed']for x in changes if x['arm']=='ptr_suffix'))
if __name__=='__main__':collect()

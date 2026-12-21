"""Audit each repair against the original paired populations."""
from cl_reopen import *
from cl_alias import H,V,HIST
from cl_alias_report import read as earlier,path as parent,evaluation
from cl_delta_report import save,grouped,DEST
import argparse,numpy as np
KEYS=('ordinary','unrelated','review','fallback','stale','direct_F','direct_action','direct_full','direct_J',
      'direct_edit','hard3_F','inv3_F','one_at_a_time_F','vote81_F','fit81_F','inv9_F','frozen_F')
def read(m,s,h,k,base):
    f=locate(m,s,h,k)
    a=load(f/'complete.json')
    assert tuple(a[y]for y in ('model','seed','history','arm'))==(m,s,h,k)
    p=parent(m,s,h,'other')
    assert a['parent']==p.name and a['parent_sha']==sha(p/'complete.json')
    assert all(sha(f/'code'/t)==x for t,x in load(f/'hashes.json').items())
    assert load(p/'hashes.json').items()<=load(f/'hashes.json').items()
    assert a['adapter']==sha(f/'adapter/adapter_model.safetensors')
    assert a['log']==sha(logpath(s))and a['manifest']==sha(MANIFEST)
    assert a['train']['fp']==spec(s,k)['train']and a['train']['rows']==NB*STEPS[-1]
    assert a['curve']==sha(f/'curve.npy')and a['scores']==sha(f/'scores.npz')
    tr=np.load(f/'curve.npy',allow_pickle=False)
    assert tr.shape==(STEPS[-1],2)and np.isfinite(tr).all()
    assert a['counts']['train']==a['train']['tokens']and a['counts']['steps']==STEPS[-1]
    assert 0<a['counts']['eval']-len(STEPS)*sum(v['tokens']for v in a['eval'].values())<8192
    with np.load(f/'scores.npz',allow_pickle=False)as reader:data=dict(reader)
    result={t:{}for t in STEPS}
    for name,z in base.items():
        assert a['eval'][name]['fp']==load(p/'complete.json')['eval'][name]['fp']
        for t in STEPS:
            v=data.pop(str(t)+'_'+name)
            assert v.shape==z.shape and np.isfinite(v).all()
            result[t][name]=v
    assert not data
    result[0]=base
    return result,dict(model=m,seed=s,h=h,arm=k,run=f.name,last_loss=tr[-32:,0].mean(),seconds=a['total_s'],
                  train_s=a['train_s'],peak=a['peak_mib'],**a['counts'])
def outcome(s,c,logs,prior,hist):
    views=[evaluation(s,h,c,'other',logs[h],prior[h]) for h in hist]
    stats={k:np.stack([r[0][k]for r in views])for k in KEYS}
    act=np.stack([r[1]['active']for r in views])
    stats['oracle']=np.ones((len(hist),H)) if c=='A' else np.tile(np.array([len(np.unique(a,axis=0))/len(hist)for a in act.transpose(1,0,2)]),(len(hist),1))
    return stats
def collect(m,arms,seeds=SEEDS,suffix=''):
    dest=DEST/('reopen_'+m+suffix)
    logs=defaultdict(list)
    for s in seeds:
        prior={h:earlier(m,s,h,'warm')[0]for h in HIST}
        base={h:earlier(m,s,h,'other')[0]for h in HIST}
        old={c:outcome(s,c,base,prior,HIST)for c in ('A','B')}
        init=old['B']['frozen_F'].all(0);gone=old['B']['stale'].all(0)
        assert np.all(old['B']['oracle'][:,gone]==.25)
        for k in arms:
            matrix={}
            for h in HIST:
                matrix[h],charge=read(m,s,h,k,base[h])
                logs['cost'].append(charge)
            for c in ('A','B'):
                initial=old[c]
                samples=dict(all=np.ones(H,bool))
                if c=='B':samples.update(initial=init,constant=gone,strict=init&gone)
                for step in (0,*STEPS):
                    panel={h:matrix[h][step]for h in HIST}
                    z=outcome(s,c,panel,prior,HIST)if step else dict(initial)
                    z['original_limit']=initial['oracle']
                    for t in ('direct_F','direct_full','direct_action','ordinary','inv3_F','unrelated','review'):
                        z[t+'_change']=z[t].astype(float)-initial[t]
                        if t!='direct_action':
                            z[t+'_lost']=initial[t]&~z[t]
                            z[t+'_gained']=(~initial[t])&z[t]
                    z['satisfied_then_stale']=z['frozen_F']&initial['stale']
                    z['restored']=z['satisfied_then_stale']&z['direct_F']
                    if step==PRIMARY:
                        for i in range(H):
                            logs['requests'].append(dict(model=m,seed=s,arm=k,cohort=c,idx=i,acquired=int(init[i])if c=='B'else '',
                               collapsed=int(gone[i])if c=='B'else '',**{t:float(v[:,i].mean())for t,v in z.items()}))
                    for sub,mask in samples.items():
                        if not mask.any():continue
                        ctx=dict(model=m,seed=s,arm=k,step=step,cohort=c,subset=sub,n=int(mask.sum()))
                        row=dict(**ctx,**{t:float(v[:,mask].mean())for t,v in z.items()})
                        logs['split'].append(row)
                        if step in (0,PRIMARY)and c=='B'and sub in ('all','strict'):
                            print(s,k,step,c,sub,mask.sum(),*[round(100*row[t],2)for t in
                                  ('ordinary','direct_F','direct_full','inv3_F','direct_action','unrelated')],flush=True)
                        for h in HIST:
                            logs['agents'].append(dict(**ctx,h=h,**{t:float(v[h,mask].mean())for t,v in z.items()}))
    keys=['model','arm','step','cohort','subset']
    panel=logs['split'];columns=list(panel[0])[7:]
    idx={tuple(row[t]for t in ('seed','arm','step','cohort','subset')):row for row in panel}
    sets=defaultdict(list)
    for row in panel:
        sets[tuple(row[t]for t in keys)].append(row)
        for ref in arms:
            b=idx[row['seed'],ref,row['step'],row['cohort'],row['subset']]
            logs['effects'].append(dict(seed=row['seed'],base=ref,**{t:row[t]for t in keys},**{t:row[t]-b[t]for t in columns}))
    logs['effects_mean']=list(grouped(logs['effects'],['base',*keys],columns,True))
    logs['means']=list(grouped(panel,keys,columns,True))
    for g,group in sets.items():
        n=sum(x['n']for x in group)
        logs['pooled'].append(dict(**dict(zip(keys,g)),requests=n,**{t:sum(r[t]*r['n']for r in group)/n for t in columns}))
    for key,v in logs.items():save(dest/(key+'.csv'),v)
    print('verified',len(logs['cost']),'repairs',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='olmo1')
    p.add_argument('--pilot',action='store_true');p.add_argument('--initial',action='store_true')
    a=p.parse_args()
    if a.pilot:collect(a.model,('nondefault',),(11,),'_pilot')
    elif a.initial:collect(a.model,('nondefault',),SEEDS,'_primary')
    else:collect(a.model,TYPES if a.model=='olmo1'else TYPES[:3])

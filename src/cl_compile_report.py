"""Attribute success, error and invocation counts to the active runtime. Check paired releases."""
from cl_compile import *
import argparse
def collect(model='olmo1',subset=ARMS,suffix=''):
    dest=DEST/('compile_'+model+suffix)
    cols=['model','method','policy','feedback','style']
    measures=['first','later','all_success','accuracy','error','all_visits','compile_cost','execution_cost','total_cost','tool','revisions']+['q'+str(j)for j in range(STEPS)]
    summaries=[];meta=[];rawtot=0;groups=[]
    for k in subset:
        keys=defaultdict(list)
        details=[]
        for s in SEEDS:
            z,h,c=verify(model,s,k);meta.append(c)
            for feedback,style,policy,j in product((0,1),range(2),POLICIES,(0,1)):
                records=rollout(s,z,h,policy,feedback,j,style)
                for r in records:
                    base=dict(model=model,seed=s,method=k,policy=policy,feedback=feedback,style=STYLES[style])
                    keys[policy,feedback,style,s,r['i']].append(r)
                    details.append(dict(**base,**r))
        save(dest/('log_'+k+'.csv'),details)
        rawtot+=len(details)
        for (p,t,v,s,i),both in keys.items():
            assert len(both)==2
            a,b=sorted(both,key=lambda r:r['target_changed'])
            assert a['target_changed']==0 and b['target_changed']==1
            data=dict(model=model,seed=s,method=k,policy=p,feedback=t,style=STYLES[v],i=i,domain=a['domain'],ambiguous=a['ambiguous'],
               target=b['first'],irrelevant=a['first'],require_both=a['first']*b['first'])
            measures_this={u:.5*(a[u]+b[u])for u in measures}
            data.update(measures_this)
            if t and p in ADAPT:assert data['later']==1.0
            if not data['ambiguous']and p in ADAPT:assert data['accuracy']==1.0
            if p=='stale':assert not data['target']and data['irrelevant']
            groups.append(data)
        print('verified',k,len(details),'release streams',flush=True)
    scorecols=measures+['target','irrelevant','require_both']
    save(dest/'cost.csv',meta)
    save(dest/'paired_items.csv',groups)
    split,mean=aggregate(dest,'rates',groups,cols,scorecols)
    restricted,submean=aggregate(dest,'support',groups,cols,scorecols,('ambiguous',))
    for name,case in [('all',split),('separate',restricted)]:
        idx={(v['method'],v['feedback'],v['style'],v['seed'],v.get('ambiguous',-1),v['policy']):v for v in case}
        diff=[]
        for key,v in idx.items():
            if v['policy'] not in ('early','late','project','version'):continue
            for p in POLICIES:
                other=idx[key[:-1]+(p,)]
                diff.append(dict(**{t:v[t]for t in cols},seed=v['seed'],base=p,ambiguous=v.get('ambiguous',-1),
                     **{q:v[q]-other[q]for q in scorecols}))
        save(dest/('effects_'+name+'.csv'),diff)
        save(dest/('effects_'+name+'_means.csv'),list(grouped(diff,cols+['base','ambiguous'],scorecols,True)))
    for info in (mean,submean):
        for r in info:
            if r['method']!='hit' or r['style']!='main'or not r['feedback']or not r.get('ambiguous',1):continue
            print('tie'if 'ambiguous'in r else 'all',r['policy'],
                *(round(100*r[w],1)for w in ('first','target','irrelevant','require_both','later','accuracy')),
                *(round(r[w],3)for w in ('error','compile_cost','execution_cost','tool')))
    print('verified',rawtot,'rollouts,',rawtot*STEPS*VISITS,'interactions')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='olmo1');p.add_argument('--trial',action='store_true')
    a=p.parse_args()
    if a.trial:collect(a.model,('hit',),'_trial')
    else:collect(a.model)

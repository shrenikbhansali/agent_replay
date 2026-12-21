"""Profile decision audit and scoring, from raw outputs of both reply orders."""
from cl_horizon import *
from cl_delta_report import save,grouped,DEST
from cl_address import load
import sys
BASE=DEST/'personal'
def locate(m,s,k):
    path,=ROOT.glob(f'runs/personal_{m}_{s}_{k}_*/complete.json')
    return path.parent
def verify(m,s,k):
    path=locate(m,s,k)
    assert all(sha(path/'code'/n)==v for n,v in load(path/'hashes.json').items())
    d=load(path/'complete.json')
    assert (d['population'],d['source'],d['model'],d['method'],d['seed'])==(fp(pool()[0]),HASH,m,k,s)
    if k=='oracle':
        assert d['counts']['train']==0
    else:
        assert d['train']['fp']==fp(stream(s,k)) and d['train']['tokens']==d['counts']['train']
        assert d['counts']['steps']==T
        assert d['split']==fp(partition(s))
        assert sha(path/'adapter/adapter_model.safetensors')==d['adapter']
        assert sha(path/'curve.npy')==d['curve']and np.isfinite(np.load(path/'curve.npy')).all()
        if k!='warm':
            ref=locate(m,s,'warm')
            assert d['parent_hash']==sha(ref/'complete.json') and d['parent']==ref.name
            assert d['reload']<.3 and load(path/'hashes.json')==load(ref/'hashes.json')
    cost=dict(model=m,seed=s,arm=k,job=path.name,peak_mib=d['peak_mib'],total_s=d['total_s'],train_s=d.get('train_s',0.),
              eval_s=sum(x['eval_s']for x in d['tests'].values()),**d['counts'])
    return d,path,cost
def log(d,path,tag,rows):
    e=d['tests'][tag]
    q=path/(tag+'.npz')
    assert e['raw']==sha(q)
    if tag!='oracle':assert e['fp']==fp(rows)
    with np.load(q)as z:logits=z['logits'];actions=z['actions'];keys=z['uid']
    assert np.isfinite(logits).all()
    assert np.array_equal(actions.reshape(-1),[x[1]for x in rows])
    assert np.array_equal(keys,[x[2]for x in rows[::2*logits.shape[-2]]])
    assert len(set(keys))==len(keys)
    scores=(evaluate_oracle if tag=='oracle'else decisions)(logits,actions)
    assert {k:{u:float(v.mean())for u,v in r.items()}for k,r in scores.items()}==e['scores']
    return scores,keys
def by_user(keys):
    u=pool()[0]
    U=np.array([u[j]['user']for j in keys])
    return U,np.array([v.split('/')[0]for v in U])
def equal(users):
    _,uid,cnt=np.unique(users,return_inverse=True,return_counts=True)
    return 1./(cnt[uid]*len(cnt))
def audit(models=('olmo1','olmo7','olmo13')):
    diag=[];costs=[];ref=None
    for m in models:
        d,path,cost=verify(m,11,'oracle')
        a,ix=log(d,path,'oracle',oracle())
        if ref is None:ref=ix
        assert np.array_equal(ref,ix)
        U,G=by_user(ix)
        costs.append(cost)
        for rule,v in a.items():
            for part in ['all',*sorted(set(G))]:
                keep=G==part if part!='all'else np.ones(len(ix),bool)
                for weight in ['item','user']:
                    wt=equal(U[keep])if weight=='user'else None
                    fields=['old','new','F','swap','balanced','blank_old']
                    row=dict(model=m,rule=rule,part=part,weight=weight,n=int(keep.sum()),nusers=len(set(U[keep])),
                             **{k:np.average(v[k][keep],weights=wt)if k in v else ''for k in fields})
                    diag.append(row)
                    if part=='all'and weight=='item':print(m,rule,*(round(100*row[k],1)for k in fields if row[k]!=''))
    save(BASE/'diagnostic.csv',diag);save(BASE/'diagnostic_costs.csv',costs)
def collect(models=('olmo1','olmo7'),seeds=SEEDS,arms=('warm',*ARMS),label=''):
    records=[];pairs=[];costs=[];users=[]
    for m,s in product(models,seeds):
        allm={}
        for k in arms:
            d,path,cost=verify(m,s,k)
            allm[k]=d,path;costs.append(cost)
        for c,v in product(COHORTS,('first','extra')):
            tag=c+'_'+v
            rows=test(s,c,v)
            summary={};truth=None
            for k,(d,path)in allm.items():
                a,ix=log(d,path,tag,rows)
                if truth is None:truth=ix
                assert np.array_equal(truth,ix)
                U,G=by_user(ix)
                f=dict(model=m,cohort=c,variant=v,seed=s,arm=k)
                for o,value in a.items():
                    keys=list(value)
                    summary[k,o]=value
                    for wt in ['item','user']:
                        r=equal(U)if wt=='user'else None
                        records.append(dict(**f,rule=o,weight=wt,n=len(ix),nusers=len(set(U)),**{j:np.average(z,weights=r)for j,z in value.items()}))
                    if o=='sym':
                        for user in sorted(set(U)):
                            loc=U==user
                            users.append(dict(**f,user=user,n=int(loc.sum()),**{j:z[loc].mean()for j,z in value.items()}))
            for (k,o),a in summary.items():
                for h in arms:
                    if h==k:continue
                    f=dict(model=m,cohort=c,variant=v,seed=s,arm=k,control=h,rule=o)
                    b=summary[h,o]
                    for w in ('item','user'):
                        wt=equal(U)if w=='user'else None
                        g={j:np.average(a[j].astype(float)-b[j].astype(float),weights=wt)for j in a}
                        pairs.append(dict(**f,weight=w,n=len(ix),F_wins=int((a['F']&~b['F']).sum()),F_losses=int((~a['F']&b['F']).sum()),
                                          **g))
        print('checked',m,s,len(arms),flush=True)
    folder=BASE/label
    cols=['model','arm','cohort','variant','rule','weight']
    avg=list(grouped(records,cols,keys,True))
    delta=list(grouped(pairs,cols+['control'],keys,True))
    for f,v in [('runs',records),('means',avg),('paired',pairs),('diff',delta),('costs',costs),('users',users)]:
        if v:save(folder/(f+'.csv'),v)
    for r in avg:
        if r['rule']=='sym'and r['weight']=='item'and (r['cohort']=='new'or r['variant']=='first'):
            print(*(r[k]for k in cols[:4]),*(round(r[k]*100,1) for k in ('ordinary','F','R','all5','edited','stale')))
    print('checked',len(costs),'trajectories',len(users),'user rows')
if __name__=='__main__':
    if 'oracle'in sys.argv:audit()
    elif 'trial'in sys.argv:collect(seeds=[11],arms=['warm'],label='trial')
    else:collect()

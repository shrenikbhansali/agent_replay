"""Intervene on registered replies and displayed preference independently; score paired worlds."""
from cl_profiles import *
from cl_delta_report import DEST,save,grouped
from cl_address import load
from pathlib import Path
import csv,argparse
SYSTEMS=('direct','prior','dispatch','current','any','store')

def read(m,s,k,w,design,probes):
    f,=ROOT.glob(f'runs/profiles_{m}_{s}_{k}_{w}_*/complete.json')
    d=load(f);path=f.parent
    assert (d['model'],d['seed'],d['method'],d['world'])==(m,s,k,w)
    assert d['source']==HASH and d['population']==fp(pool()[0]) and d['partition']==fp(partition(s))
    assert sha(path/'adapter/adapter_model.safetensors')==d['adapter']
    assert all(sha(path/'code'/q)==v for q,v in load(path/'hashes.json').items())
    if k!='warm':
        base=ROOT/'runs'/d['parent']
        assert sha(base/'complete.json')==d['parent_hash'] and load(base/'hashes.json')==load(path/'hashes.json')
        assert d['reload']<.3
    assert sha(path/'curve.npy')==d['curve'] and np.isfinite(np.load(path/'curve.npy')).all()
    x=design[s,k,w]
    assert d['train']['fp']==x['train'] and int(x['count'])==d['train']['rows']==N*int(x['batch'])
    assert d['counts']['steps']==N and d['train']['tokens']==d['counts']['train']
    data={}
    for c,h in product(COHORTS,VARIANTS):
        key=c+'_'+h;ev=d['tests'][key]
        file=path/(key+'.npz')
        assert sha(file)==ev['raw'] and ev['fp']==probes[s,c,h]['fp']==fp(tests(s,c,h))
        with np.load(file)as f:
            z=f['logits'];ix,f0=basis(s,c,h)
            assert np.isfinite(z).all() and np.array_equal(f['ids'],ix) and np.array_equal(f['flip'],f0)
        assert decode_profiles(z,s,c,h,w,k)==ev['scores']
        data[c,h]=decisions(z,f0)
    return data,dict(model=m,seed=s,method=k,world=w,job=path.name,train_s=d['train_s'],total_s=d['total_s'],
              peak_mib=d['peak_mib'],reload=d.get('reload',0),examples=int(x['count']),eval_s=sum(e['seconds']for e in d['tests'].values()),**d['counts'])

def route(kind,p,warm,registered):
    """Index 0 is a query without a list. The last two are the two *explicit* requests."""
    assert kind in SYSTEMS
    if kind=='direct':return p
    if kind=='prior':return warm
    if kind=='any':return np.concatenate((p[:,:1],warm[:,1:]),1)
    if kind=='store':
        # Privileged external store gives a profile value, not the corresponding reply.
        # Pass the displayed value for L0/L1. Ask with the registered value elsewhere.
        default=warm[np.arange(len(warm)),4+registered][:,None]
    else:default=p[:,:1]
    return np.concatenate((np.repeat(default,4,axis=1),(p if kind=='current'else warm)[:,4:]),axis=1)

def weight(ids):
    data=pool()[0]
    users=np.array([data[i]['user'] for i in ids])
    _,ui,freq=np.unique(users,return_inverse=True,return_counts=True)
    return 1./freq[ui],len(freq)

def joint(a,b,y,z,cohort):
    assert (a.shape==b.shape)and np.array_equal(y[:,4:],z[:,4:])
    assert ((y[:,:4]!=z[:,:4])==(cohort==NEW)).all()
    s,t=score(a,y),score(b,z)
    memflip=(a[:,:4]!=b[:,:4]).all(axis=2)
    same=(a[:,4:]==b[:,4:]).all(axis=2)
    return {**{'pair_'+key:s[key]&t[key]for key in s},
            **{'mean_'+key:(s[key].astype(float)+t[key])*.5 for key in s},
            'changed_D':memflip[:,0],'changed_memory':memflip.all(1),'fixed_live':same.all(1),
            'right_dependencies':memflip.all(1)&same.all(1),'ordinary_and_lost':s['D']&t['D']&~(s['F']&t['F'])}
def check():
    for s,c,h in product(SEEDS,COHORTS,VARIANTS):
        y,z=[truth(s,c,h,w)for w in (0,1)]
        u=np.random.default_rng(s).integers(0,2,size=(*y.shape,1))
        ct=joint(u,u,y,z,c)
        if c==NEW:assert not any(ct['pair_D']) and not any(ct['pair_J'])
        assert ct['fixed_live'].all()
        a=y[:,:,None];b=z[:,:,None]
        ideal=joint(a,b,y,z,c)
        assert all(ideal[k].all()for k in ('pair_M','pair_J','pair_D','pair_F'))
        for v in (y,z):
            warm=np.zeros_like(a);warm[:,5]=1
            x=np.zeros_like(a);x[:,0,0]=v[:,0]
            for k in ('store','dispatch'):assert np.array_equal(route(k,x,warm,v[:,0]),v[:,:,None])
            assert np.array_equal(route('current',v[:,:,None],warm,v[:,0]),v[:,:,None])
            assert not score(route('current',x,warm,v[:,0]),v)['F'].any()
    print('verified paired scoring')

def collect(m='olmo1',seeds=SEEDS,methods=METHODS,folder='profiles'):
    out=DEST/(folder+'_'+m)
    design={(int(x['seed']),x['method'],int(x['world'])):x for x in csv.DictReader(open(DEST/'profiles_check.csv'))}
    probes={(int(x['seed']),x['cohort'],x['variant']):x for x in csv.DictReader(open(DEST/'profiles_probes.csv'))}
    costs=[];first=[];rates=[];gains=[];individual=[];items=[]
    for s in seeds:
        levels={}
        for k,w in [('warm',0),*product(methods,(0,1))]:
            levels[k,w],c=read(m,s,k,w,design,probes)
            costs.append(c)
        for c,h in product(COHORTS,VARIANTS):
            ids,flip=basis(s,c,h)
            weights,nu=weight(ids)
            base=dict(model=m,seed=s,cohort=c,variant=h)
            answers=[truth(s,c,h,w)for w in (0,1)]
            reg=[np.array([register(s,c,w)[i]for i in ids])for w in (0,1)]
            for symm,warm in levels['warm',0][c,h].items():
                fields=dict(**base,decision=symm)
                initial=score(warm,answers[0])
                before={j:v for j,v in initial.items()if c==OLD or j in ('L0','L1','F')}
                for label,wt in [('item',None),('user',weights)]:
                    first.append(dict(**fields,weight=label,n=len(ids),users=nu,**{key:np.average(before[key],weights=wt)if key in before else ''for key in initial}))
                data={}
                for k,system in product(methods,SYSTEMS):
                    if system=='prior' and k!=methods[0]:continue
                    a,b=[route(system,levels[k,w][c,h][symm],warm,reg[w])for w in (0,1)]
                    metrics=joint(a,b,*answers,c)
                    metrics.update(lost_F=initial['F']&~metrics['pair_F'],gained_F=~initial['F']&metrics['pair_F'],
                          old_loss_F=initial['F'].astype(float)-metrics['mean_F'],
                          lost_F_with_D=initial['F']&~metrics['pair_F']&metrics['pair_D'])
                    if system in ('current','dispatch','store'):
                        if system!='current':assert np.array_equal(metrics['pair_F'],initial['F'])
                        if system!='store':assert np.array_equal(metrics['pair_D'],metrics['pair_M'])
                    if system=='prior'and c==NEW:assert not metrics['pair_D'].any()
                    data[k,system]=metrics
                    controls=dict(**fields,method=k,system=system)
                    if system=='direct'and symm=='sym':
                        for j,i in enumerate(ids):
                            items.append(dict(**controls,attribute=int(i),**{key:float(v[j])for key,v in metrics.items()}))
                    for name,wt in [('item',None),('user',weights)]:
                        rates.append(dict(**controls,weight=name,n=len(ids),users=nu,**{key:np.average(v,weights=wt)for key,v in metrics.items()}))
                    if system=='direct':
                        for w,p in enumerate((a,b)):
                            v=score(p,answers[w])
                            individual.append(dict(**controls,world=w,n=len(ids),**{key:float(t.mean())for key,t in v.items()}))
                for (k,t),stats in data.items():
                    if t=='prior':continue
                    for v,b in dict.fromkeys([('other','direct'),('blank','direct'),(k,'direct'),(k,'current')]):
                        if (v,b)not in data or(v,b)==(k,t):continue
                        if t=='direct' and b=='direct'and v==k:continue
                        gains.append(dict(**fields,method=k,system=t,base=v,comparison=b,
                         **{key:(a.astype(float)-data[v,b][key]).mean()for key,a in stats.items()}))
    save(out/'cost.csv',costs);save(out/'initial.csv',first)
    for c in COHORTS:
        subset=[x for x in first if x['cohort']==c]
        metrics=[j for j in initial if subset[0][j]!='']
        means=list(grouped(subset,['model','cohort','variant','decision','weight'],metrics,True))
        save(out/('initial_'+c+'.csv'),means)
        for r in means:
            if r['weight']=='item'and r['decision']=='sym':print('warm',c,r['variant'],*[round(100*r[k],1)for k in ('F','J')if k in r])
    if not methods:return
    keys=list(next(iter(data.values())))
    cols=['model','cohort','variant','decision','method','system']
    for name,rows,other,measures in [('rates',rates,['weight'],keys),('effects',gains,['base','comparison'],keys),('individual',individual,['world'],list(initial))]:
        save(out/(name+'.csv'),rows)
        avg=list(grouped(rows,cols+other,measures,True))
        save(out/(name+'_means.csv'),avg)
        if name=='rates':
            for r in avg:
                if r['decision']=='sym'and r['weight']=='item'and r['cohort']==NEW and (r['system']=='direct'or r['method']=='other'):
                    print(r['variant'],r['method'],r['system'],*[round(100*r[k],1)for k in ('pair_D','mean_F','pair_F','pair_M','pair_J','lost_F_with_D')])
    save(out/'items.csv',items)
    print('verified',len(costs),'runs',len(items),'paired item scores')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',nargs='?',default='olmo1');p.add_argument('--check',action='store_true');p.add_argument('--warm',action='store_true')
    a=p.parse_args()
    if a.check:check()
    elif a.warm:collect(a.model,methods=(),folder='profiles_warm')
    else:collect(a.model)

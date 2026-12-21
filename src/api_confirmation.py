"""Run 272. Estimate fixed-stream effects by paired question, never treating seeds as data."""
from api_data import ROOT,OUT,dump,order,fn,sha,read,write
from api_seeds import SEEDS,METHODS,identify
from api_budget import details
from api_held import get,agent
from api_replay import proof
from api_plan import planfile
from api_law import compact
from api_balance import measures
from api_report import save
import numpy as np,sys,csv,math
from collections import Counter
import itertools,subprocess
GUIDE='olmo7'
def ingest(code,split,t=3):
    obj=get(code,t,split,GUIDE)
    values=obj['observations']
    plan=read(planfile(split))['plan']
    data=read(fn(split,'tasks'));y=read(fn(split,'y'))
    source=read(fn('train','tasks'))
    archived={source[u]['name']for u in list(source)[:691*(t+1)]}
    assert archived==set(read(fn('train','pages')))
    group=[];ids=[]
    runs,resource=details(code,t,split,GUIDE)
    assert list(values)==[r['uid']for r in runs]
    max_res=0
    for basic,(u,r)in zip(runs,values.items()):
        hit=data[u]['tools'].index(y[u]['first'])
        z=compact(plan[u]['orders'][GUIDE],hit,*r['index'])
        obs=measures(r['calls'],z,[k in archived for k in r['names']])
        assert np.isclose(obs['none_gap'],basic['bare_delta'])
        assert obs['costres']<1e-8 and set(basic).isdisjoint(obs)
        max_res=max(max_res,obs['costres'])
        basic.update(obs)
        basic['rank']=r['ok']
        for k in ['rare_cross','cold_cross','frozen_joint','independent','pick','shuffle','split','oracle','twopages','none']:
            basic['joint_vs_'+k]=basic['joint']-basic[k]
        basic['split_vs_rare']=basic['split']-basic['rare_cross']
        basic['best_archive']=max(basic['pagecache_together'],basic['pagecache_apart'])
        ids.append((u,r['group'],r['held'],r['reused']))
    proof_data=read(proof(code))
    states=proof_data['states']
    stats=dict(job=code,checkpoints=len(states),cases=len(ids),max_res=max_res,attempts=len(source),
            passed=sum(v['passed'] for v in states),stored=len(states[3]['approved']),
            doc=sum(v['shown'] for v in states),composed=sum(v['combined'] for v in states),
            missing=obj['missing'],noops_changed=obj['changed'],prompts=obj['stats']['prompts'],outputs=obj['stats']['output'])
    for i,v in enumerate(states):stats[f'passed_{i}']=v['passed']
    costs=[]
    for pol in dict.fromkeys(r['policy']for r in resource):
        data=[r for r in resource if r['policy']==pol]
        assert len(data)==len(ids)
        costs.append(dict(job=code,policy=pol,**{k:np.mean([r[k]for r in data])for k in
                     ('success','new_pages','retrieval','input','generated')}))
    keys=list(runs[0])[4:]
    vals=np.array([[r[k] for k in keys] for r in runs])
    assert np.isfinite(vals).all()
    return ids,keys,vals,stats,costs
def pool(x,group):
    # columns are estimands; rows are requests. Raw pair residuals include all repeated requests per dyad.
    pairs,z=np.unique(group,return_inverse=True)
    n,p=x.shape
    tools=sorted(set(t for g in pairs for t in g.split('|')))
    incidence=np.array([[t in g.split('|')for g in pairs] for t in tools],float)
    assert np.all(incidence.sum(0)==2)
    total=np.zeros((len(pairs),p))
    np.add.at(total,z,x)
    rows=np.bincount(z)
    assert rows.sum()==n and np.allclose(total.sum(0),x.sum(0))
    pair_avg=(total/rows[:,None]).mean(0)
    mean=x.mean(0)
    rng=np.random.default_rng(266)
    freq=rng.multinomial(len(pairs),np.full(len(pairs),1/len(pairs)),size=4000)
    l,h=np.quantile((freq@total)/(freq@rows)[:,None],[.025,.975],axis=0)
    retained=(1-incidence)@rows
    ok=retained>0
    loo=((1-incidence)[ok]@total)/retained[ok,None]
    if not ok.any():loo=np.full((1,p),np.nan)
    er=total-rows[:,None]*mean
    e=incidence@er
    # Residual products for all ordered row pairs sharing any function, counted exactly once.
    variance=((e*e).sum(0)-(er*er).sum(0))/n**2
    variance=np.where(np.abs(variance)<1e-18,0,variance)
    se=np.sqrt(np.where(variance<0,np.nan,variance))
    return dict(n=n,pairs=len(pairs),tools=len(tools)),dict(mean=mean,pairmean=pair_avg,lo=l,hi=h,slo=loo.min(0),
          shi=loo.max(0),dse=se,dlo=mean-1.96*se,dhi=mean+1.96*se)
def summarize(x,group):
    info,v=pool(x.mean(0),group)
    mean=x.mean(1)
    v.update(smin=mean.min(0),smax=mean.max(0),ssd=mean.std(0,ddof=1)if len(mean)>1 else np.full(x.shape[-1],np.nan))
    return dict(seeds=len(mean),**info),v
def test():
    from api_report import paired
    from api_factor import sensitivity
    for n in (10,71,538):
        rng=np.random.default_rng(420+n)
        group=['|'.join(sorted(map(str,rng.choice(9,size=2,replace=False))))for i in range(n)]
        x=rng.normal(size=(n,6));e=x-x.mean(0)
        info,a=pool(x,group)
        lo,hi=paired(x,group,4000)
        assert np.allclose(lo,a['lo'])and np.allclose(hi,a['hi'])
        sl,sh=sensitivity(x,group)
        assert np.allclose(sl,a['slo'])and np.allclose(sh,a['shi'])
        adjacent=np.array([[bool(set(g.split('|'))&set(k.split('|')))for k in group]for g in group])
        check=np.diag(e.T@adjacent@e)/n**2
        assert ((check>=0)==np.isfinite(a['dse'])).all()
        assert np.allclose(check[check>=0],np.square(a['dse'][check>=0]))
    print('bootstrap, omission, shared tool sandwich checks passed',flush=True)
def lock():
    for line in (ROOT/'logs/lock272.sha256').read_text().splitlines():
        s,f=line.split()
        assert sha(ROOT/f)==s,(f,'changed since 272 test lock')
def run(split,tag,m,methods,seeds):
    lock();test()
    allstats=[];cost=[];ids=None;cols=None
    base={};summary=[];byseed=[]
    for method in methods:
        waves=[]
        for seed in seeds:
            label=f'{m}-{method}-{seed}'
            case,k,x,s,c=ingest(identify(label),split)
            if ids is None:ids,cols=case,k
            assert ids==case and cols==k
            allstats.append(s);cost+=c
            waves.append(x)
            print(label,'accepted',s['passed'],'max token gap',round(s['max_res'],10),'null discrepancies',s['noops_changed'],flush=True)
        base[method]=np.stack(waves)
    keys,group,held,reuse=map(np.array,zip(*ids))
    assert len(set(keys))==len(keys)
    if split=='confirm':
        assert (len(keys),len(set(group)),int((held>0).sum()),int((held==2).sum()),int((reuse==0).sum()))==(1321,314,560,89,578)
        devgroups={v['group'] for v in get(agent('1-pair'),3,'dev')['observations'].values()}
        assert set(group).isdisjoint(devgroups)
        assert set(keys).isdisjoint(read(fn('train','tasks')))
    cases=dict(all=np.ones(len(ids),bool),seen=held==0,held=held>0,unseen=held==2,novel=reuse==0,
               seen_novel=(held==0)&(reuse==0))
    cells=dict(base)
    for a,b in [('pair','visible'),('pair','mix'),('mix','visible'),('blind','pair'),('target','pair'),('blind','visible')]:
        if a in base and b in base:cells[a+'--'+b]=base[a]-base[b]
    assert len(set(cols))==len(cols)
    show=['none','twopages','joint','fill_apart','random_gap','fill_gap','address','net']
    focus=['none','twopages','tworeads','oracle','joint','independent','rare_cross','cold_cross','shuffle','pick',
           'frozen_joint','joint_vs_rare_cross','joint_vs_cold_cross','joint_vs_pick','joint_vs_frozen_joint','joint_vs_independent',
           'rank','pagecache_apart','pagecache_together','unbounded_apart','fill_apart','fill_together','random_apart',
           'random_together','random_gap','fill_gap','none_gap','address','net','apart_gain','together_gain']
    for name,allx in cells.items():
        for sub,msk in cases.items():
            if not msk.any():continue
            x=allx[:,msk,:]
            include=cols if sub=='all' else focus
            vec=x[:,:,[cols.index(k)for k in include]]
            info,metrics=summarize(vec,group[msk])
            for j,metric in enumerate(include):
                row=dict(size=m,policy=name,subset=sub,metric=metric,**info,**{k:v[j]for k,v in metrics.items()})
                summary.append(row)
                if metric in focus:
                    byseed.extend(dict(size=m,policy=name,subset=sub,metric=metric,seed=seed,mean=v)for seed,v in zip(seeds,vec[:,:,j].mean(1)))
            if sub=='all':
                print(name,' '.join(f'{k}={metrics["mean"][cols.index(k)]:.4f}'for k in show),flush=True)
                if name=='pair--visible':
                    r=next(v for v in summary if v['policy']==name and v['subset']=='all'and v['metric']=='address')
                    print('PRIMARY',r,flush=True)
    prefix=f'test272_{split}_{tag}_m{m}_'
    for what,rs in [('summary',summary),('seeds',byseed),('audit',allstats),('cost',cost)]:
        save(OUT/(prefix+what+'.csv'),rs)
    mat=np.stack(list(base.values()))
    assert mat.shape==(len(methods),len(seeds),len(ids),len(cols))
    np.savez_compressed(OUT/(prefix+'records.npz'),uid=keys,groups=group,held=held,reuse=reuse,
        policies=methods,seeds=seeds,columns=cols,records=mat)
if __name__=='__main__':
    if sys.argv[1]=='test':test();lock()
    else:
        split,tag,m=sys.argv[1:4]
        methods=sys.argv[4].split(',')if len(sys.argv)>4 and sys.argv[4]!='all'else METHODS
        seeds=list(map(int,sys.argv[5:]))if len(sys.argv)>5 else list(SEEDS)
        run(split,tag,m,methods,seeds)

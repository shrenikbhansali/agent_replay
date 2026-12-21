"""Exact simulator comparisons with missing record copies and independently changed settings."""
from cl_revise_engine import *
import argparse
KEEP_METRICS=METRICS[:12]+['resolution']
def collect(m,seeds,label):
    started=time.monotonic()
    out=DIR/(m+label)
    earlier={(int(v['seed']),round(float(v['rate'])*20)):v for v in csv.DictReader((DIR/'prior_seed.csv').open())}
    stronger={(int(v['seed']),round(float(v['rate'])*20)):v for v in csv.DictReader((DIR/'service_seed.csv').open())}
    checkfile=ROOT/'notes/217_revisions_pre.md'
    manifest={p.name:sha(p)for p in [SOLVER,Path(__file__),checkfile,ROOT/'notes/217_static_limit.md',
              ROOT/'notes/217_prior.md',*[ROOT/'src'/(v+'.py')for v in
              ['cl_visit','revisable_policy','cl_revise_prior','cl_revise_genie','cl_revise_engine','cl_revise_check']]]}
    result=defaultdict(list)
    with compile_solver()as api:
        for s in seeds:
            pub=public(s)
            for h in (0,1):
                source=folder(m,s,h,'shuffle')
                manifest[source.name]=sha(source/'complete.json')
                z,obs=model(m,s,h,pub)
                env=base(s,h,pub)
                seed_cache=[]
                for unit in RATES:
                    v=earlier[s,unit];g=stronger[s,unit]
                    y=sample(s,pub,env,unit)
                    cached={}
                    for held in KEEPS:
                        res,q,gap,changes=simulate(api,env,z,y,held,2.)
                        if unit==1 and held==15:
                            replay(env,pub,obs,y,held,2.,res,strategy='joint',r=h)
                        err=res[:,:,:,0];mean=err.mean((0,1))
                        if held==0:cached[unit]=err[:,:,4]
                        assert np.array_equal(err[:,:,4],cached[unit])
                        assert not unit==0 or not res[:,:,:,5].any()
                        seed_cache.append(dict(unit=unit,held=held,log=fp(np.round(q,7).tolist()),panel=fp(y.tolist())))
                        assert abs(1.*q[:,2].mean()/B-res[:,:,0,9].mean())<1e-6
                        initial=dict(model=m,seed=s,h=h,rate=unit/20,held=held)
                        for j,k in enumerate(METHODS):
                            info={t:res[:,:,j,METRICS.index(t)].mean()for t in KEEP_METRICS}
                            info.update(gap=gap.mean()/B,changes=changes.mean(),cost_bound=(gap.mean()/B+2*changes.mean()),
                                  vs_linked=float(v['linked'])-mean[j],vs_genie=float(v['genie'])-mean[j],
                                  vs_service=float(g['service'])-mean[j],vs_anonymous=float(v['bound'])-mean[j],
                                  switch=(res[:,:,j,12]!=res[:,:,j,14]).mean(),
                                  rebind=(res[:,:,j,12]!=res[:,:,j,13]).mean(),
                                  better=(err[:,:,j]<err[:,:,1]).mean(),worse=(err[:,:,j]>err[:,:,1]).mean(),
                                  broken=((err[:,:,1]==0)&(err[:,:,j]>0)).mean(),repaired=((err[:,:,1]>0)&(err[:,:,j]==0)).mean())
                            for ix,op in enumerate(METHODS):
                                info['vs_'+op]=mean[ix]-mean[j]
                            result['agents'].append(dict(**initial,method=k,**info))
                        # Visit-position means measure the cost or benefit of sharing older feedback.
                        for ix in range(B):
                            result['trajectory'].append(dict(**initial,pos=ix+1,**{k:err[:,ix,j].mean()for j,k in enumerate(METHODS)}))
                manifest[source.name+'_schedules']=seed_cache
                print('verified',m,s,h,round(time.monotonic()-started,1),flush=True)
    keys=list(info)
    by=['model','rate','held','method']
    result['split']=list(grouped(result['agents'],by+['seed'],keys))
    result['mean']=list(grouped(result['split'],by,keys,True))
    for v in result['mean']:
        rows=[r for r in result['split']if all(v[k]==r[k]for k in by)]
        assert len(rows)==len(seeds)
        for t in keys:
            if t.startswith('vs_'):
                v[t+'_wins']=sum(r[t]>1e-8 for r in rows)
                v[t+'_ties']=sum(abs(r[t])<=1e-8 for r in rows)
        if v['method']=='joint':
            print(v['rate'],v['held'],*(round(v[k],4)for k in 'mistakes vs_local vs_fixed vs_fallback vs_center vs_genie vs_service'.split()))
    for key,data in result.items():save(out/(key+'.csv'),data)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('verified revision report',m,len(result['agents'])*B*ORDERS*REPEATS,'visits',flush=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('model',choices=('olmo7','olmo1','olmo7full','olmo1full'))
    cli.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    cli.add_argument('--label',default='')
    args=cli.parse_args()
    assert args.label or tuple(args.seeds)==SEEDS
    collect(args.model,args.seeds,args.label)

"""Final deployment readout for exposure schedules. Verify all models before loading targets."""
import os,sys,sqlite3,itertools,collections,functools
import repeat852 as run
from repeat852 import trial,ROOT,Path,config,ARMS,put,hx,load,sha
from turn851 import rank,REPS,MODES,SERVE
from grade712 import np,write
import grade712 as syntax
OUT=ROOT/'results/program/853'
METRICS=('joint','method','arguments','valid','declared','copies','inputs','tokens')
VIEWS=('D','F','R','L','mean','min')
COMPS=('TR','RC','RS','RP','TC','TS','TP','CP')
def seal(m):
    spec=load(trial.loc(m));verified={};data={};same={};costs=[]
    for v in ARMS:assert (run.dest(config(m,'0',v))/'checked.json').exists()
    for v in ARMS:
        a=config(m,'0',v);d,s,digest=run.access(a);data[v]=d
        assert s['train']==spec['bills'][v] and all(s['fees'][k]==x for k,x in spec['serve'].items()if k!='maxin')
        for i,b in enumerate(s['train']):
            keep={k:h for k,h in b.items()if k not in ('policy','padded','signs','tensors','schedule')}
            assert same.setdefault(i,keep)==keep
        assert same.setdefault('routes',hx(d['routes']))==spec['serve']['index']==hx(d['routes'])
        verified[v]=digest
        costs.append(dict(model=m,policy=v,seed=a.seed,device=s['device'],job=s['job'],seconds=s['elapsed'],
              **{k:sum(b[k]for b in s['train'])for k in ('n','steps','inputs','outputs','padded')},
              **{'serve_'+k:t for k,t in s['fees'].items()if isinstance(t,int)}))
        print('verified',m,v,flush=True)
    assert set(ARMS)==set(data)==set(verified)
    return data,verified,costs
def grade(m):
    data,verified,costs=seal(m)
    syntax.test();extra=rank.extra
    assert load(extra.LOCK)['pins']==extra.pins()
    truth={q['key']:q for q in extra.fetch('reference')}
    names,records=trial.old.state(3)[:2]
    seen={trial.basic.call(x)for x in records}
    # Enrolment hashes escaped Unicode. The learning stream uses UTF-8.
    cross={hx(x['action']):extra.hx(x['action'])for x in truth.values()}
    assert len(set(cross.values()))==len(cross)==50 and set(cross)=={hx(k)for k in names}
    assert len(truth)==1169 and dict(collections.Counter(extra.hx(x['action'])for x in truth.values()))==load(extra.LOCK)['counts']
    rows=[];digest={}
    for v in ARMS:
        d=data[v];assert set(d['routes'])==set(truth)
        for k,x in sorted(truth.items()):
            assert set(d['routes'][k])==set(SERVE)
            for view in SERVE:
                z=d['proposals'][d['routes'][k][view]]
                assert digest.setdefault((k,view),z['digest'])==z['digest']
                method,stats=syntax.check(z,x)
                rows.append(dict(model=m,key=k,api=hx(x['action']),release=x['at']+1,
                   novel=int(trial.basic.call(x)not in seen and bool(x['args'])),
                   policy=v[0],block=v[1],view=view,**stats,declared=int(method in names),
                   copies=int(z['text'].strip()in seen),inputs=z['inputs'],tokens=z['outputs']))
    assert len(rows)==1169*len(ARMS)*6
    return rows,verified,costs
def exposures(m):
    out=[];summ=[]
    fixed=load(trial.loc(m))['practice']
    for v in ARMS:
        z=trial.schedule(v)[1]
        assert fixed[v]==z
        for x in z:
            assert x['excess']==2*x['plus']-x['n']
            out.append(dict(**x,absolute=abs(x['excess']),proportion=x['excess']/x['n']))
        for level,n in [('request',74),('api',37)]:
            g=[x for x in z if x['level']==level]
            assert len(g)==n and sum(x['excess']for x in g)==0 and sum(x['n']for x in g)==912
            a=np.asarray([x['excess']for x in g]);f=np.array([x['n']for x in g])
            if v[0]=='T' and level=='request':assert np.max(abs(a))<=1
            if v[0]=='P' and level=='api':
                # A sign per request. The two archives of one tool need not have equal use counts.
                for r in g:
                    p,q=[t['n']for t in z if t['level']=='request'and t['api']==r['api']]
                    assert abs(r['excess'])==abs(p-q)
            summ.append(dict(policy=v[0],block=v[1],level=level,n=n,skew=a.mean(),excess=abs(a).mean(),
                 max_excess=abs(a).max(),abs_proportion=abs(a/f).mean(),absolute_share=abs(a).sum()/f.sum(),
                 perfectly_balanced=int(np.sum(a==0)),constant=int(np.sum(abs(a)==f))))
    return out,summ
def draw(cohort,nboot=10000):
    rng=np.random.default_rng(11850);size=len(cohort)
    w=np.zeros((nboot+1,size));w[0]=1
    for t in sorted(set(cohort)):
        idx=np.flatnonzero(np.asarray(cohort)==t);n=len(idx)
        w[1:,idx]=rng.multinomial(n,[1/n]*n,size=nboot)
        assert np.all(w[:,idx].sum(axis=1)==n)
    assert np.all(w.sum(axis=1)==size)
    return w/size
def views(x):
    # [resample, block, policy, display, metric]. Take minima per fit within each resample.
    assert x.ndim==5 and x.shape[3]==4
    return np.concatenate([x,x.mean(axis=3,keepdims=True),x.min(axis=3,keepdims=True)],axis=3)
def analyze(m,rows,draws=10000):
    seq=collections.defaultdict(list);examples=collections.defaultdict(set);stage={}
    for z in rows:
        a=z['api'];assert stage.setdefault(a,z['release'])==z['release']
        value=[z[k]for k in METRICS]
        for sub in (('all','novel')if z['novel']else('all',)):
            examples[sub,a].add(z['key'])
            seq[sub,a,z['block'],z['policy'],z['view']].append(value)
    assert len(stage)==50 and sum(i<4 for i in stage.values())==37
    means={k:np.mean(v,axis=0)for k,v in seq.items()}
    scores=[];effects=[];byapi=[]
    for sub in ('all','novel'):
        for part in ('earlier','last','all'):
            names=sorted(a for a in stage if examples[sub,a]and(part=='all'or (part=='last')==(stage[a]==4)))
            assert names
            meta=dict(model=m,part=part,subset=sub,n=sum(len(examples[sub,a])for a in names),apis=len(names))
            w=draw([stage[a]for a in names],draws)
            for retrieval in ('W','E'):
                array=np.asarray([[[[means[sub,a,b,p,h]for h in ('D','F','R'+retrieval,'L'+retrieval)]
                          for p in MODES]for b in REPS]for a in names])
                assert array.shape==(len(names),3,5,4,len(METRICS))
                if part=='all':
                    for ai,a in enumerate(names):
                        for bi,b in enumerate(REPS):
                            for pi,p in enumerate(MODES):
                                for hi,h in enumerate(VIEWS[:4]):
                                    byapi.append(dict(model=m,subset=sub,key=a,release=stage[a],n=len(examples[sub,a]),
                                          retrieval=retrieval,block=b,policy=p,view=h,**dict(zip(METRICS,array[ai,bi,pi,hi],strict=True))))
                z=views((w@array.reshape(len(names),-1)).reshape((len(w),)+array.shape[1:]))
                for b in ('mean',*REPS):
                    tab=z.mean(axis=1)if b=='mean'else z[:,int(b)-1]
                    def add(target,arm,v):
                        lo,hi=np.quantile(v[1:],[.025,.975],axis=0)
                        for j,h in enumerate(VIEWS):
                            for k,metric in enumerate(METRICS):
                                target.append(dict(**meta,retrieval=retrieval,block=b,policy=arm,view=h,metric=metric,
                                    value=v[0,j,k],lo=lo[j,k],hi=hi[j,k]))
                    for i,p in enumerate(MODES):add(scores,p,tab[:,i])
                    for u,t in COMPS:add(effects,u+'-'+t,tab[:,MODES.index(u)]-tab[:,MODES.index(t)])
                del z,tab
    return dict(means=scores,effects=effects,api=byapi)
def main(m):
    exposed,summary=exposures(m)
    rows,refs,fees=grade(m)
    tables=analyze(m,rows)
    tables.update(cases=rows,exposure=exposed,discrepancy=summary,costs=fees)
    folder=OUT/m;folder.mkdir(parents=True,exist_ok=False)
    files={k:write(folder/(k+'.csv'),v)for k,v in tables.items()}
    print('sealed',put(folder/'checked.json',dict(model=m,job=os.environ['SLURM_JOB_ID'],history=refs,files=files,
           rank=sha(rank.OUT/'checked.json'),audit=sha(trial.loc(m)),plan=sha(rank.PLAN),
           code={p.name:sha(p)for p in map(Path,[__file__,run.__file__,trial.__file__,syntax.__file__])})),flush=True)
if __name__=='__main__':os.umask(0o077);main(*sys.argv[1:])

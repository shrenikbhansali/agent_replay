"""Evaluate the interaction between randomized replay exposure and actual deployment."""
import sqlite3,sys,os,itertools,collections,functools
import train728 as trainer
from train728 import ROOT,Path,hx,put,sha,load,src
import grade712 as grade
import paired724 as estim
from paired724 import np,write
OUT=ROOT/'results/program/729'
METRICS=('joint','method','arguments','valid','declared','tokens','inputs','copies')
def collect(b,arms):
    truth=grade.tape()
    seen={src.old.call(q)for q in src.old.state(3)[1]}
    menu=set(src.old.state(3)[0])
    contract=load(src.loc('olmo'+b))
    raw=[];fees=[];check={};refs={};stable=collections.defaultdict(dict)
    for v in arms:
        a=src.config('olmo'+b,'0',v)
        tape,z,proof=trainer.access(a)
        refs[v]=dict(job=z['job'],receipt=proof)
        assert all(not row['routes']and not row['proposals']for row in tape[:-1])
        for i,r in enumerate(z['bills']):
            x=r['train']
            for k in ('n','old','steps','outputs','order','labels','history'):assert stable[i].setdefault(k,x[k])==x[k]
            if v in src.BALANCED:
                for k in ('inputs','fresh_display','earlier_display','multiset'):assert stable[i].setdefault(k,x[k])==x[k]
            fees.append(dict(b=b,policyjob=z['job'],**x,**{'read_'+k:w for k,w in r['ask'].items()}))
        read=tape[-1]
        check.setdefault('routes',read['routes'])
        assert check['routes']==read['routes']and set(read['routes'])==set(truth)
        for code,ans in read['proposals'].items():
            assert check.setdefault(code,ans['digest'])==ans['digest']
        for k,x in truth.items():
            nm=x['action']
            api=hx(nm)
            prior=x['at']<3
            y=contract['assign']['X1'].get(api)
            pair=y['pair']if y else -1
            if y:assert y['stage']==x['at']
            eff=contract['assign'].get(v,{}).get(api,{}).get('sign',0)
            op=src.old.call(x);known=op in seen
            assert set(read['routes'][k])==set(src.EVAL)
            for view,u in read['routes'][k].items():
                p=read['proposals'][u]
                name,s=grade.check(p,x)
                raw.append(dict(model=b,policy=v,key=k,api=api,at=x['at'],pair=pair,assignment=eff,view=view,
                   seen=int(known),empty=int(not x['args']),joint=s['joint'],method=s['method'],arguments=s['arguments'],
                   valid=s['valid'],declared=int(name in menu),tokens=p['outputs'],inputs=p['inputs'],copies=int(p['text'].strip()in seen)))
    assert len(raw)==len(arms)*1600
    return raw,fees,refs
def causal(b,arms,rows):
    reps=[c for c in '123'if 'X'+c in arms and 'Y'+c in arms]
    if not reps:return [],[],[]
    active=set('X'+r for r in reps)|set('Y'+r for r in reps)
    by=collections.defaultdict(dict);units=collections.defaultdict(set)
    for x in rows:
        v=x['policy'];q=(x['at'],x['pair'])
        if x['pair']<0 or v not in active:continue
        g=q+(x['api'],x['key'])
        k=(v[-1],x['assignment'],x['view'])
        assert k not in by[g]and x['assignment']in (-1,1)
        by[g][k]=x;units[q].add(x['api'])
    assert len(by)==576 and len(units)==18 and all(len(a)==2 for a in units.values())
    labels=sorted(units)
    cells=[(rep,t,view)for rep in reps for t in (1,-1)for view in ('full','blank')]
    rng=np.random.default_rng(11729)
    boot=np.zeros((10000,18))
    for z in range(3):
        ids=[j for j,k in enumerate(labels)if k[0]==z];assert len(ids)==6
        boot[:,ids]=rng.multinomial(6,[1/6]*6,size=10000)/18
    effects=[];detail=[];table=[]
    for panel,include in [('all',lambda r:True),('seen',lambda r:r['seen']),
                      ('novel_nonempty',lambda r:not r['seen']and not r['empty'])]:
        group=collections.defaultdict(lambda:collections.defaultdict(list))
        for g,obs in sorted(by.items()):
            assert set(obs)==set(cells)
            if not include(next(iter(obs.values()))):continue
            group[g[:2]][g[2]].append(np.array([[obs[k][s]for s in METRICS]for k in cells],float))
        if not group:continue
        avail=sorted(group);num=sum(len(xx)for d in group.values()for xx in d.values())
        count=sum(map(len,group.values()))
        if panel=='all':assert num==576 and avail==labels and count==36
        # For secondary summaries, reweight represented APIs equally rather than equal pairs.
        bypair=np.array([np.mean([np.mean(a,axis=0)for a in group[k].values()],axis=0)for k in avail])
        arr=bypair.reshape(len(avail),len(reps),2,2,len(METRICS))
        weights=np.array([len(group[p])/count for p in avail])
        fixed=dict(model=b,panel=panel,n=num,apis=count,pairs=len(avail))
        for label,ii in [('mean',range(len(reps)))]+[(j,[i])for i,j in enumerate(reps)]:
            mat=arr[:,list(ii)].mean(1)
            # First index after pair means assigned display. Second means deployed display.
            ff=mat[:,0,0];fz=mat[:,0,1];zf=mat[:,1,0];zz=mat[:,1,1]
            diff=(ff-fz-zf+zz)/2
            for n,x in [('full_full',ff),('full_blank',fz),('blank_full',zf),('blank_blank',zz),
                        ('match',(ff+zz)/2),('mismatch',(fz+zf)/2),('full_effect',ff-zf),
                        ('blank_effect',zz-fz),('D',diff)]:
                mu=weights@x
                table.append(dict(**fixed,rep=label,cell=n,**dict(zip(METRICS,mu,strict=True))))
                if n not in ('D','full_effect','blank_effect','match','mismatch'):continue
                if panel=='all':
                    ci=np.quantile(boot@x,[.025,.975],axis=0)
                    drops=(len(avail)*mu-x)/(len(avail)-1)
                    for g,r in zip(avail,x,strict=True):
                        detail.append(dict(model=b,rep=label,cell=n,stage=g[0],pair=g[1],**dict(zip(METRICS,r))))
                for col,k in enumerate(METRICS):
                    row=dict(**fixed,rep=label,metric=k,contrast=n,estimate=mu[col],wins=int(sum(x[:,col]>0)))
                    if panel=='all':row.update(lo=ci[0,col],hi=ci[1,col],least=drops[:,col].min(),most=drops[:,col].max())
                    else:row.update(lo='',hi='',least='',most='')
                    effects.append(row)
    return effects,detail,table
def practical(b,arms,raw):
    pool=estim.Design('ste','0')
    data=collections.defaultdict(dict)
    for r in raw:
        k=('0',r['key'])
        assert pool.data[k]['service']==r['api']
        name=r['policy']+'.'+r['view']
        assert name not in data[k]
        data[k][name]=r
    assert set(data)==set(pool.tags)
    names=sorted(data[pool.tags[0]])
    pairs={}
    for v in arms:
        pairs[v+'.full-blank']=estim.diff(v+'.full',v+'.blank')
        for u in ['B','F','Z','R','I','Q','E']:
            if u not in arms or u==v:continue
            if v!='B'and u!='B':continue
            if u=='B':continue
            for d in ['full','blank']:
                pairs[f'{v}-{u}.'+d]=estim.diff(v+'.'+d,u+'.'+d)
            pairs[f'{v}-{u}.mean']=[(a+'.'+d,w)for a,w in [(v,.5),(u,-.5)]for d in src.EVAL]
    if 'F'in arms and 'Z'in arms:
        pairs['F-Z.x']=estim.interaction('F.full','F.blank','Z.full','Z.blank')
        pairs['F.full-Z.blank']=estim.diff('F.full','Z.blank')
    means=[];effects=[];deploy=[]
    for metric in METRICS:
        matrix={name:np.array([data[k][name][metric]for k in pool.tags])for name in names}
        for subset in ['all','earlier','latest']:
            m,ef=pool.analyze(matrix,pairs,subset)
            means.extend(dict(model=b,metric=metric,**x)for x in m)
            effects.extend(dict(model=b,metric=metric,**x)for x in ef)
            if metric=='joint':
                values={x['system']:x['estimate']for x in m}
                for v in arms:
                    f=values[v+'.full'];z=values[v+'.blank']
                    deploy.append(dict(model=b,panel=subset,arm=v,full=f,blank=z,mean=(f+z)/2,weaker=min(f,z)))
    return means,effects,deploy
def run(b,*arms):
    grade.test()
    assert b in '71'and set(arms)<=set(src.CELLS)and len(arms)==len(set(arms))
    rows,budgets,refs=collect(b,arms)
    print('checked',b,arms,len(rows),flush=True)
    estimates,detail,table=causal(b,arms,rows)
    means,effects,deploy=practical(b,arms,rows)
    tables=dict(cases=rows,fees=budgets,contrasts=estimates,pairs=detail,cells=table,means=means,effects=effects,deploy=deploy)
    dst=OUT/b/('_'.join(arms));dst.mkdir(exist_ok=False,parents=True)
    files={k:write(dst/(k+'.csv'),v)for k,v in tables.items()if v}
    print('verified',put(dst/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],tables=files,proofs=refs,
          pins={p.name:sha(p)for p in [Path(__file__),Path(grade.__file__),Path(trainer.__file__),Path(src.__file__),
           Path(estim.__file__),Path(estim.original.__file__),src.DOC]})))
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])

"""Evaluate committed choices on time-indexed requests after serving. Shared resampling across weight histories."""
import sqlite3,sys,os,collections,itertools,functools,subprocess,math
from pathlib import Path
import consult740 as router
from consult740 import fitted,src,ROOT,hx,sha,put,load,syntax
from grade712 import np,write
OUT=ROOT/'results/program/741'
MODES=router.MODES+('rate','oracle')
METRICS=('joint','method','arguments','valid','declared','prior','copied','near_copy','show','inputs','outputs','audit_cost','tokens')
PRIMARY=('joint','method','arguments','show','tokens')
def ensure(model,arms):
    for v in arms:
        a=src.config(model,'0',v)
        if not (router.path(a)/'locked.json').exists():
            subprocess.run([sys.executable,router.__file__,'lock',model,v],check=True)
        assert (router.path(a)/'locked.json').exists()
def evaluate(p,g,names,learnt,retained,top,view):
    op,r=syntax.check(p,g)
    r.update(declared=int(op in names),prior=int(op in learnt),inputs=p['inputs'],outputs=p['outputs'],
        copied=0,near_copy=0,show=int(view in ('L','R')),audit_cost=0,tokens=p['inputs']+p['outputs'])
    if r['valid']:
        args=syntax.parse(p)[1]
        out=src.call(dict(action=op,args=args))
        r['copied']=int(out in retained);r['near_copy']=int(out in top)
    return {k:r[k]for k in METRICS}
def collect(model,arms):
    # All choices must exist before accessing any held-out label.
    assert all((router.path(src.config(model,'0',v))/'locked.json').exists()for v in arms)
    syntax.test()
    gold=syntax.tape()
    assert len(gold)==800
    heard={src.call(x)for x in src.old.state(3)[1]}
    mat=collections.defaultdict(dict);features={};proofs={};receipts=[];checks=[];auditlog=[];frozen={}
    for v in arms:
        a=src.config(model,'0',v)
        locked,run,z,proof=router.read(a);proofs[v]=proof
        auditlog.extend(dict(weight=v,**r)for r in locked['review'])
        for i,(block,plan,bills)in enumerate(zip(run,locked['plan'],z['bills'],strict=True)):
            j=min(3,i+1)
            learnt=src.old.state(i)[0];names=src.old.state(j)[0]
            mem={x['key']:x for x in src.memory(j)}
            available={src.call(x)for x in mem.values()}
            train=bills['train'];read=bills['ask']
            economics={k:x for k,x in train.items()if type(x)==int}
            ctl=plan['controls']
            fees={k:'audit_'+k for k in ('inputs','outputs','checks','global_gain')}
            receipts.append(dict(model=model,weight=v,**economics,**{'eval_'+k:x for k,x in read.items()if type(x)==int},
                                   **{val:ctl[k]for k,val in fees.items()}))
            fixed={f:train[f]for f in ('order','labels','outputs','steps','n','history','old','new','distinct')}
            fixed.update({f:read[f]for f in ('data','index')})
            assert frozen.setdefault(i,fixed)==fixed
            choices=plan['choices']
            assert set(choices)=={k for k,w in gold.items()if w['at']<=j}
            n=len(choices);cost=(ctl['inputs']+ctl['outputs'])/n
            rate=sum(x['modes']['audit']=='R'for x in choices.values())/n
            for k,record in sorted(choices.items()):
                g=gold[k];api=hx(g['action']);target=src.call(g)
                assert g['action']in names and (g['at']<=i)==(g['action']in learnt)
                row=(i,k)
                demos=[mem[h]for h in record['demos']]
                top=[src.call(h)for h in demos]
                source=g['at'];unseen=int(source>i)
                fields=dict(key=k,api=api,checkpoint=i+1,release=j+1,source=source+1,installed=unseen,
                    contains=int(target in available),repeat=int(target in heard),empty=int(not g['args']),
                    top_method=int(api==record['api']),top_exact=int(target==top[0]),
                    near_new=record['unpractised'],near_possible=int(target in top))
                assert features.setdefault(row,fields)==fields
                outputs={w:block['proposals'][block['routes'][k][w]]for w in src.VIEWS}
                outputs['copy']=dict(text=top[0],stopped=True,special=False,inputs=0,outputs=0)
                scores={w:evaluate(y,g,names,learnt,available,top,w)for w,y in outputs.items()}
                assert scores['copy']['joint']==fields['top_exact']and scores['copy']['method']==fields['top_method']
                assert scores['copy']['copied']==1
                routed={}
                for rule,view in record['modes'].items():
                    value=dict(scores[view])
                    if rule in ('global','audit','archive'):
                        value['audit_cost']=cost;value['tokens']+=cost
                    routed[rule]=value
                # Same marginal retrieval rate within each release as the self-check rule, independent of query.
                routed['rate']={s:rate*scores['R'][s]+(1-rate)*scores['D'][s]for s in METRICS}
                routed['oracle']=scores['R']if scores['R']['joint']>scores['D']['joint']else scores['D']
                assert set(routed)==set(MODES)
                for w,u in routed.items():
                    label=v+'.'+w
                    assert label not in mat[row]
                    mat[row][label]=tuple(u[f]for f in METRICS)
                log=dict(model=model,weight=v,**fields,gain=record['gain'],selected=record['modes']['audit'])
                for w in src.VIEWS:
                    for f in ('joint','method','arguments','valid','inputs','outputs','copied','near_copy'):
                        log[w+'_'+f]=scores[w][f]
                checks.append(log)
        print('checked',model,v,len(checks),flush=True)
    keys=sorted(features);names=[a+'.'+v for a in arms for v in MODES]
    assert len(keys)==2592 and len(names)==len(set(names))
    assert all(set(mat[k])==set(names)for k in keys)
    vals=np.array([[mat[k][v]for v in names]for k in keys],float)
    assert vals.shape==(2592,len(names),len(METRICS))and np.isfinite(vals).all()
    assert np.max(vals[:,:,:9])<=1 and np.min(vals)>=0
    assert all(np.array_equal(vals[:,names.index(x+'.copy')],vals[:,names.index(arms[0]+'.copy')])for x in arms)
    return names,[features[k]for k in keys],vals,dict(cases=checks,costs=receipts,audit=auditlog),proofs
def comparisons(arms):
    pairs=[]
    for v in arms:
        prefix=v+'.'
        for x,y in [('R','D'),('L','R'),('F','D'),('R','copy'),('age','R'),('age','D'),('audit','R'),('audit','age'),
                    ('audit','D'),('audit','F'),('audit','L'),('audit','global'),('audit','rate'),('audit','archive'),('audit','reverse'),
                    ('oracle','audit'),('oracle','age')]:
            pairs.append((prefix+x,prefix+y))
    if 'B'in arms:
        for other in arms:
            if other=='B':continue
            for x in ('D','R','L','F','age','audit'):
                pairs.append(('B.audit',other+'.'+x))
                if x!='audit':pairs.append(('B.'+x,other+'.'+x))
    for v in arms:
        if v in src.VIEWS:
            for u in arms:
                if u in src.VIEWS and v!=u:pairs.append((v+'.'+v,u+'.'+u))
    return list(dict.fromkeys(pairs))
def contexts(x):
    if x['checkpoint']==4:
        c=['end','end_last'if x['source']==4 else'end_prior']
    else:c=['mixed','new'if x['installed']else'earlier']
    tags=list(c)
    for t in c:
        if not x['repeat']and not x['empty']:tags.append(t+'_novel')
        if not x['contains']:tags.append(t+'_absent')
        if x['contains']:tags.append(t+'_stored')
    return tags
def estimate(model,arms,names,rows,vals):
    # Bootstrap APIs within each release of introduction. The same draw follows an API across all observations.
    pools=collections.defaultdict(set);folds=collections.defaultdict(lambda:collections.defaultdict(lambda:collections.defaultdict(list)))
    for n,r in enumerate(rows):
        pools[r['source']].add(r['api'])
        for c in contexts(r):folds[c][r['checkpoint']][r['api']].append(n)
    units=sorted(set.union(*pools.values()));napi=len(units);order={a:j for j,a in enumerate(units)}
    assert napi==50 and [len(pools[k])for k in range(1,5)]==[12,13,12,13]
    rng=np.random.default_rng(11741)
    boot=np.zeros((10000,napi))
    for s in sorted(pools):
        idx=[order[k]for k in sorted(pools[s])]
        boot[:,idx]=rng.multinomial(len(idx),[1/len(idx)]*len(idx),10000)
    metrics=[METRICS.index(k)for k in PRIMARY]
    pairs=comparisons(arms)
    means=[];effects=[];stage=[]
    for c,steps in sorted(folds.items()):
        contribution=np.zeros((napi,len(names),len(METRICS)))
        mass=np.zeros(napi);entries=[];num=0;eligible=set()
        for i,d in sorted(steps.items()):
            local=[];count=0
            for api,indices in d.items():
                x=vals[indices].mean(axis=0)
                u=order[api];contribution[u]+=x/(len(steps)*len(d));mass[u]+=1/(len(steps)*len(d))
                count+=len(indices);local.append(x);eligible.update(rows[q]['key']for q in indices)
            point=np.mean(local,0)
            entries.append(point)
            for j,v in enumerate(names):
                stage.append(dict(model=model,group=c,stage=i,condition=v,n=count,apis=len(d),**dict(zip(METRICS,point[j],strict=True))))
            num+=count
        base=dict(model=model,group=c,n=num,unique=len(eligible),apis=int(np.sum(mass>0)),stages=len(steps))
        value=contribution.sum(0)
        assert np.allclose(value,np.mean(entries,axis=0))and np.isclose(mass.sum(),1)
        for j,v in enumerate(names):means.append(dict(**base,condition=v,**dict(zip(METRICS,value[j],strict=True))))
        if c not in ('mixed','earlier','new','end'):continue
        assert num=={'mixed':1792,'new':608,'earlier':1184,'end':800}[c]
        assert np.allclose(boot@mass,1)
        cube=contribution[:,:,metrics]
        post=(boot@cube.reshape(napi,-1)).reshape(len(boot),len(names),len(metrics))
        for x,y in pairs:
            u,w=names.index(x),names.index(y)
            low,high=np.quantile(post[:,u,:]-post[:,w,:],[.025,.975],axis=0)
            for l,(f,pos)in enumerate(zip(PRIMARY,metrics,strict=True)):
                records={f'stage{q}':float('nan')for q in (1,2,3,4)}
                for key,val in zip(sorted(steps),entries,strict=True):records['stage'+str(key)]=val[u,pos]-val[w,pos]
                effects.append(dict(**base,x=x,y=y,metric=f,estimate=value[u,pos]-value[w,pos],
                    lo=low[l],hi=high[l],**{k:v if math.isfinite(v)else''for k,v in records.items()}))
        del post
    return dict(means=means,effects=effects,stage=stage)
def main(model,arms):
    assert len(set(arms))==len(arms) and set(arms)<=set(src.CELLS)and arms
    ensure(model,arms)
    names,rows,vals,tables,proofs=collect(model,arms)
    tables.update(estimate(model,arms,names,rows,vals))
    target=OUT/model/('_'.join(arms));target.mkdir(exist_ok=False,parents=True)
    files={k:write(target/(k+'.csv'),v)for k,v in tables.items()}
    pins=router.pins();pins[Path(__file__).name]=sha(Path(__file__))
    print('verified',put(target/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],code=pins,files=files,proofs=proofs)))
def test():
    # Generate nonconstant deterministic mock rates and compare the primary point estimate to direct enumeration.
    r=[];arms=['B','D','R'];names=[v+'.'+u for v in arms for u in MODES]
    for t in range(1,5):
        for k,total in enumerate([12,13,12,13],1):
            if k>min(4,t+1):continue
            for a in range(total):
                for q in range(16):
                    r.append(dict(api=f'{k}-{a}',source=k,checkpoint=t,key=f'{k}-{a}-{q}',installed=int(k>t),empty=0,contains=q%3,repeat=q%2))
    x=np.random.default_rng(42).random((2592,len(names),len(METRICS)))
    stats=estimate('mock',arms,names,r,x)
    for g in ['mixed','new','earlier','end']:
        got=next(row['joint']for row in stats['means']if row['condition']==names[0]and row['group']==g)
        buckets=collections.defaultdict(list)
        for n,row in enumerate(r):
            if g in contexts(row):buckets[row['checkpoint']].append(x[n,0,0])
        want=np.mean([np.mean(z)for z in buckets.values()])
        assert abs(want-got)<1e-10
    print('mock checks: time-indexed API weighting and identical repeated draw membership')
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1:]==['test']:test()
    else:main(sys.argv[1],sys.argv[2:])

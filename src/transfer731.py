"""Compare archive-estimated shifts and published contextual calibration baselines on sealed endpoint scores."""
import sqlite3,os,sys,collections,itertools,math
import trie730 as scores
from prefix723 import spec,src,Path,ROOT,load,put,hx,sha
from paired724 import Design,original,diff,interaction,np,write
OUT=ROOT/'results/program/731'
RANDOM=['random%02d'%j for j in range(32)]
def probability(y):
    z=np.exp(y-y.max(-1,keepdims=True))
    return z/z.sum(-1,keepdims=True)
def center(mat):return mat-mat.mean(-1,keepdims=True)
def pool(mat,group):
    out=np.zeros_like(mat)
    for g in sorted(set(group)):
        idx=np.array(group)==g
        out[...,idx]=mat[...,idx].mean(-1,keepdims=True)
    return out
def test():
    r=np.random.default_rng(10722)
    group=[1,2,1,4,4,4]
    x=r.normal(size=(30,6));beta=pool(r.normal(size=(1,6)),group)
    full=x+beta+r.normal(size=(30,1))
    d=pool((full[:10]-x[:10]).mean(0),group)
    assert np.allclose(center(full[10:]-d),center(x[10:]))
    assert np.allclose(probability(full-d),probability(x))
    assert np.max(abs(center(x)-center(full)))>.01
def options(names,ages,lens,data):
    views=[str(i)for i in range(max(len(data)-3,0))]+['full']
    assert set(data)==set(views+['none','reverse'])
    a=data['full'];z=data['none']
    x=a['probe'];null=z['probe']
    rel=(a['prior']-z['prior']).mean(0)
    trend=pool(rel,ages)
    demo=(a['neutral']-z['neutral']).mean(0)
    choices=dict(raw=x,normalized=x/(1+np.asarray(lens)),blank=null,
         reversed=data['reverse']['probe'],blend=(probability(x)+probability(null))/2,
         historical=np.mean([probability(data[v]['probe'])for v in views],axis=0),
         shift=x-trend,individual=x-rel,half=x-trend/2,
         neutral=x-a['neutral'].mean(0),neutralshift=x-pool(demo,ages),
         absolute=x-a['prior'].mean(0),batch_diagnostic=x-x.mean(0))
    for j,label in enumerate(RANDOM):
        perm=sorted(range(len(names)),key=lambda k:hx([10722,j,names[k]]))
        joint=[ages[k]for k in perm]
        assert sorted(joint)==sorted(ages)
        choices[label]=x-pool(rel,joint)
    assert all(y.shape==x.shape and np.isfinite(y).all()for y in choices.values())
    order=np.array(sorted(range(len(names)),key=lambda k:hx([10725,names[k]])))
    winners={k:order[y[:,order].argmax(1)]for k,y in choices.items()}
    return winners
def vectors(data,left,right,ages,show):
    a=data[left];b=data[right]
    delta=a['probe']-b['probe'];ind=(a['prior']-b['prior']).mean(0)
    bias=pool(ind,ages)
    neutral=(a['neutral']-b['neutral']).mean(0)
    true=center(delta[:,show])
    out={'zero':(true**2).mean(1)}
    for k,t in [('shift',bias),('individual',ind),('neutralshift',pool(neutral,ages))]:
        out[k]=np.mean((true-center(t[show]))**2,axis=1)
    return out
def case(m,ds,o,arm):
    a=scores.config(m,ds,o,arm)
    x,stamp,bill=scores.access(a)
    meta=load(spec.info(m,ds,o))['meta']
    names,age,registry,keys,texts=spec.records(ds,o)
    assert names==meta['names']and age==meta['ages']and hx(keys)==meta['keys']and hx(texts)==meta['text']
    raw=np.asarray(x);views=list(registry)
    n=len(views)-2
    assert raw.shape==(len(keys),len(names))
    groups=collections.defaultdict(lambda:collections.defaultdict(list))
    index={}
    for i,(display,part,key)in enumerate(keys):
        table=groups[display][part]
        assert index.setdefault((part,len(table)),key)==key
        table.append(i)
    data={v:{part:raw[ix]for part,ix in table.items()}for v,table in groups.items()}
    ans=options(names,age,meta['lengths'],data)
    token={index['probe',i]:{k:names[x[i]]for k,x in ans.items()}for i in range(len(ans['raw']))}
    events={}
    for f,g,label in [('full','none','all')]+[(src.at(n,j),src.at(n,j+1),'step'+str(j))for j in range(1,n-1)]:
        overlap=src.names(ds,registry[f]) & src.names(ds,registry[g])if g!='none'else set(names)
        show=np.asarray([t in overlap for t in names])
        assert show.sum()>=2
        err=vectors(data,f,g,age,show)
        events[label]={index['probe',i]:{k:d[i]for k,d in err.items()}for i in range(len(token))}
    trainer,_,_=src.spec(ds,o)
    prev,fit,_=trainer.access(trainer.config(m,o,arm))
    assert fit['job']==a['source']['job']
    current=prev[-1]
    expected='none'if arm=='N'else'full'
    assert set(current['routes'])==set(token)
    for k,y in token.items():
        item=current['proposals'][current['routes'][k]['prompt']]
        y['greedy']=(original.st.parse(item)[0]if ds=='ste'else original.sg.score(item,dict(method='',args={}),set(names))[0])
    ledger=dict(name=arm,ds=ds,order=o,proof=stamp,job=bill['job'],elapsed=bill['elapsed'],
               peak=bill['peak'],**bill['fee'])
    return token,events,ledger
def comparisons(arms,options):
    r={}
    for a in arms:
        def tag(o):return a+'.'+o
        for x in options:
            if x not in ('raw','random_mean')and x not in RANDOM:r[tag(x)+'-raw']=diff(tag(x),tag('raw'))
        for x in ['blank','absolute','individual','neutral','greedy','random_mean','half','historical']:
            r[tag('shift')+'-'+x]=diff(tag('shift'),tag(x))
    for a,b in itertools.combinations(arms,2):
        r[a+'-'+b+'.gain']=interaction(a+'.shift',a+'.raw',b+'.shift',b+'.raw')
        r[a+'-'+b+'.raw']=diff(a+'.raw',b+'.raw')
        r[a+'-'+b+'.shift']=diff(a+'.shift',b+'.shift')
    if 'M'in arms and 'N'in arms:
        for u in ['shift','raw']:
            r['M.'+u+'-N.blank']=diff('M.'+u,'N.blank')
    return r
def run(b,ds,orders,arms):
    test()
    assert all(x in 'AMN'for x in arms)
    assert orders in (('0',)if ds=='ste'else('1','12345'))
    matrix={};allpred={};transfer={};receipts=[]
    for o in orders:
        for v in arms:
            tags,z,r=case('olmo'+b,ds,o,v)
            receipts.append(r);allpred[o,v]=tags;transfer[o,v]=z
            print('read',b,ds,o,v,len(tags),r['job'],flush=True)
    # Only now attach labels to all previously computed rankings.
    design=Design(ds,orders)
    opts=list(next(iter(next(iter(allpred.values())).values())))
    targets={t:design.data[t]['target']for t in design.tags}
    records=[];fit=[]
    for v in arms:
        for key in opts:
            matrix[v+'.'+key]=np.array([int(allpred[o,v][k][key]==targets[o,k])for o,k in design.tags])
        matrix[v+'.random_mean']=np.mean([matrix[v+'.'+q]for q in RANDOM],axis=0)
        for j,tag in enumerate(design.tags):
            o,k=tag
            records.append(dict(model=b,ds=ds,order=o,arm=v,key=k,**{q:matrix[v+'.'+q][j]for q in opts+['random_mean']}))
        for o in orders:
            for label,block in transfer[o,v].items():
                kind='all'if label=='all'else'adjacent'
                keep=[k for k in sorted(block)if label=='all'or design.data[o,k]['at']<int(label[4:])]
                per=collections.defaultdict(lambda:collections.defaultdict(list))
                for k in keep:
                    dat=design.data[o,k];per[dat['service']][dat['unit']].append(k)
                def equal(x):
                    return np.mean([np.mean([np.mean([block[k][x]for k in names])for names in d.values()])for d in per.values()])
                vals={q:equal(q)for q in ['zero','shift','individual','neutralshift']}
                fit.append(dict(model=b,ds=ds,order=o,arm=v,kind=kind,display=label,n=len(keep),**vals))
    tests=comparisons(arms,opts)
    tables=collections.defaultdict(list)
    for subset in ('all','earlier','latest'):
        stats,effects=design.analyze(matrix,tests,subset)
        tables['means'].extend(stats);tables['effects'].extend(effects)
    for v in arms:
        for kind in ['all','adjacent']:
            lines=[q for q in fit if q['arm']==v and q['kind']==kind]
            vals={k:np.mean([q[k]for q in lines])for k in ['zero','shift','individual','neutralshift']}
            tables['error_ratio'].append(dict(b=b,ds=ds,arm=v,panel=kind,cells=len(lines),**{k:t/vals['zero']for k,t in vals.items()}))
        final={q['system']:q['estimate']for q in tables['means']if q['panel']=='all'}
        values=[final[v+'.'+label]for label in RANDOM]
        tables['placebo'].append(dict(b=b,ds=ds,arm=v,point=final[v+'.shift'],least=min(values),largest=max(values),
                mean=np.mean(values),ties=sum(y==final[v+'.shift']for y in values),beats=sum(final[v+'.shift']>y for y in values)))
    tables.update(dict(cases=records,errors=fit,fees=receipts))
    dest=OUT/b/ds/orders/arms;dest.mkdir(exist_ok=False,parents=True)
    files={k:write(dest/(k+'.csv'),v)for k,v in tables.items()}
    print('verified',put(dest/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],outputs=files,
        pins={p.name:sha(p)for p in [Path(__file__),Path(scores.__file__),Path(scores.raw.__file__),Path(spec.__file__),Path(original.__file__),ROOT/'src/paired724.py',spec.DOC]})))
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])


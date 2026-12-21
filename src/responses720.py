"""Measure menu effects on the same legal queries, pairing uncertainty by API or dialogue."""
import sqlite3,sys,os,itertools,collections,json,math,functools
import interface719 as reader
from interface719 import src,ROOT,Path,hx,put,load,sha
from roster718 import chat,ste
import grade712 as st
import answers693 as sg
import numpy as np
from catalogue699 import write
OUT=ROOT/'results/program/720'
METRICS=('joint','method','arguments','valid','declared','available','inview','age','inputs','outputs','copy','neighbor','correct_route','both','same')
OBSERVATIONS=('wrong','method','joint','exposed')
def prep(ds,o):
    t,n,total=src.spec(ds,o)
    if ds=='ste':
        ref=st.tape()
        labels={k:dict(at=z['at'],service=hx(z['action']),unit=k,target=z['action'])for k,z in ref.items()}
    else:
        _,__,q,ref=sg.outcomes(o)
        labels={k:dict(at=chat.src.seq(o).index(z['source']),service=z['source'],unit=q[k]['dialogue'],target=z['method'])for k,z in ref.items()}
    assert len(ref)==len(labels)==total
    catalogs,changes,mem,questions=src.source(ds,o)
    first={}
    for i,menu in enumerate(catalogs):
        for name in src.names(ds,menu):first.setdefault(name,i)
    assert all(first[g['target']]<=g['at']for g in labels.values())
    assert {g['key']for g in questions}==set(ref)
    return ref,labels,first
def parse(ds,p,g,allowed):
    if ds=='ste':op,z=st.check(p,g)
    else:op,_,z=sg.score(p,g,allowed)
    return op,z
def case(m,ds,o):
    trainer,n,total=src.spec(ds,o)
    q,routes,fee=src.material(ds,o)
    gold,meta,first=prep(ds,o)
    catalogs,changes,mem,unlabelled=src.source(ds,o)
    bykey={x['key']:x for x in mem}
    raw=[];observed=[];charges=[];checks=[]
    live=src.names(ds,catalogs[-1])
    cache={}
    for row in unlabelled:
        k=row['key'];route=routes[k];info=meta[k]
        selected=bykey[route['neighbor']]
        assert selected['at']==route['age']
        forms=src.variants(ds,o,row,selected)
        hints={view:src.names(ds,menu)for view,menu in forms.items()}
        copy=int((ste.src.call if ds=='ste'else chat.src.canonical)(selected)==(ste.src.call if ds=='ste'else chat.src.canonical)(gold[k]))
        cache[k]=dict(hints=hints,copy=copy,exact=int(src.method(ds,selected)==info['target']))
    for v in 'AMN':
        a=reader.config(m,ds,o,v);answers,receipt,result=reader.access(a)
        assert result['bill']['routes']==hx(routes) and set(answers)==set(q)
        fit=trainer.config(m,o,v)
        old,z,_=trainer.access(fit)
        assert z['job']==a['source']['job']
        original=old[-1]
        default='none'if v=='N'else'full'
        select={k:old['prompt']for k,old in original['routes'].items()}
        assert select=={k:r['tags'][default]for k,r in routes.items()}
        common=dict(model=m,source=ds,order=o,policy=v)
        charges.append(dict(**common,job=result['job'],origin=z['job'],proof=receipt,elapsed=result['elapsed'],**result['bill']))
        identical=0;changed=0;sum_old=0;sum_new=0
        for k in meta:
            info=meta[k];i=info['at'];target=info['target']
            fixed=dict(**common,key=k,at=i,service=info['service'],unit=info['unit'])
            item=routes[k];hints=cache[k]['hints'];g=gold[k]
            assert target in hints['full']and target in hints[src.at(n,i)]
            prev=original['proposals'][select[k]]
            current=answers[select[k]]
            assert prev['digest']==current['digest']
            identical+=int(prev['text']==current['text']and prev['stopped']==current['stopped'])
            po,pz=parse(ds,prev,g,live);co,cz=parse(ds,current,g,live)
            changed+=int(po!=co);sum_old+=pz['joint'];sum_new+=cz['joint']
            meta2=dict(size=item['size'],route=item['age'],same=int(item['same']),correct_route=int(i==item['age']),
              both=int(all(target in hints[vv]for vv in ('past','matched'))),neighbor=cache[k]['exact'],copy=cache[k]['copy'])
            panel={}
            for view,code in item['tags'].items():
                ans=answers[code];op,ys=parse(ds,ans,g,live)
                x=dict(joint=ys['joint'],method=ys['method'],arguments=ys['arguments'],valid=ys['valid'],
                    declared=int(op in live),available=int(target in hints[view]),inview=int(op in hints[view]),
                    age=int(first.get(op,-1)==item['age']),inputs=ans['inputs'],outputs=ans['outputs'])
                if view in src.VERS:raw.append(dict(**fixed,**meta2,view=view,**x))
                panel[view]=(op,x)
            assert panel['past']==panel[src.at(n,item['age'])]
            if item['same']:assert panel['past']==panel['matched']
            # Query eligibility here uses labels only for analysis of already sealed outputs.
            for j in range(i+1,n-1):
                name0,metric0=panel[src.at(n,j)]
                name1,metric1=panel[src.at(n,j+1)]
                assert metric0['available']==metric1['available']==1
                assert first[target]<j
                def event(name,metrics):
                    return (int(first.get(name,-1)==j),metrics['method'],metrics['joint'],int(first.get(name,-1)==j+1))
                f0,f1=event(name0,metric0),event(name1,metric1)
                assert not (f0[0]and f0[1])and not (f1[0]and f1[1])
                dd=dict(zip(OBSERVATIONS,[x-y for x,y in zip(f0,f1,strict=True)]))
                observed.append(dict(**fixed,t=j,first=f0[0],second=f1[0],right0=f0[1],right1=f1[1],full0=f0[2],full1=f1[2],**dd))
        checks.append(dict(**common,n=total,unchanged=identical,changed_method=changed,right_old=sum_old,right_new=sum_new))
    assert len(raw)==3*total*len(src.VERS)
    return raw,observed,charges,checks
def distribution(ds,rows):
    # Set the bootstrap clusters once. Every view and every release shares them.
    clusters=collections.defaultdict(set)
    for r in rows:
        if ds=='ste':clusters[str(r['at'])].add(r['service'])
        else:clusters[r['service']].add(r['unit'])
    keys=sorted(k for group in clusters.values()for k in group)
    assert len(keys)==len(set(keys))==(50 if ds=='ste'else 256)
    rng=np.random.default_rng(61720)
    samples={}
    for d,group in sorted(clusters.items()):
        n=len(group)
        array=rng.multinomial(n,[1/n]*n,size=10000)
        for j,k in enumerate(sorted(group)):samples[k]=array[:,j].astype(float)
    return samples
def aggregate(ds,orders,panel,rows,metrics,draws):
    # Contrast estimates on full strata use the prespecified weighting. Additional conditional
    # panels are descriptive since selection can remove a full API from a bootstrap draw.
    structured=collections.defaultdict(dict)
    arms=['A','M','N']
    regular=panel!='display'
    conds=src.VERS if regular else ('diag',)
    cols=[(v,view)for v in arms for view in conds]
    for r in rows:
        k=(r['order'],r.get('t',-1),r['service'],r['unit'],r['key'])
        tag=(r['policy'],r.get('view','diag'))
        assert tag not in structured[k]
        structured[k][tag]=[r[m]for m in metrics]
    if not structured:return [],[],[]
    grid=collections.defaultdict(list);seen=set();ids=collections.Counter()
    for k in sorted(structured):
        o,t,service,unit,item=k
        values=structured[k]
        assert set(values)==set(cols)
        cid=service if ds=='ste'else unit
        matrix=np.asarray([values[c]for c in cols],dtype=float)
        grid[o,t,service,cid].append(matrix)
        ids[o,t]+=1;seen.add(item)
    bycell=collections.defaultdict(lambda:collections.defaultdict(dict))
    for (o,t,service,cid),mats in grid.items():
        bycell[o,t][service][cid]=np.mean(mats,axis=0)
    cells=sorted(bycell);counts=collections.Counter(o for o,t in cells)
    assert set(orders)==set(counts)
    num=len(orders)
    weighted=collections.defaultdict(list);order_means=collections.defaultdict(list)
    detail=[]
    for o,t in cells:
        per=bycell[o,t]
        stats=[]
        for service,cluster in per.items():
            for cid,mat in cluster.items():
                stats.append(mat/len(cluster)/len(per))
                weighted[cid].append(mat/len(cluster)/len(per)/counts[o]/num)
        avg=sum(stats)
        order_means[o].append(avg)
        for (v,label),vals in zip(cols,avg,strict=True):
            detail.append(dict(ds=ds,panel=panel,order=o,t=t,arm=v,view=label,n=ids[o,t],**dict(zip(metrics,vals))))
    points={o:np.mean(mats,axis=0)for o,mats in order_means.items()}
    z=np.mean(list(points.values()),axis=0)
    ck=sorted(weighted)
    contribution=np.stack([sum(weighted[k])for k in ck])
    assert np.allclose(z,contribution.sum(axis=0))
    rep=None
    if panel in ('display','final','earlier','latest'):
        boot=np.stack([draws[c]for c in ck],axis=1)
        # No eligible stratum in these two panels is partially observed.
        rep=(boot@contribution.reshape((len(ck),-1))).reshape((10000,*z.shape))
        assert np.allclose(boot@contribution[:,0,-1],rep[:,0,-1])
    prefix=dict(ds=ds,panel=panel,positions=len(structured),requests=len(seen),clusters=len(ck),orders=num)
    means=[]
    for (v,label),mu in zip(cols,z,strict=True):
        means.append(dict(**prefix,policy=v,view=label,**dict(zip(metrics,mu))))
    comparisons=[]
    if regular:
        for v in arms:
            for w in ('full','matched','cohort','single','example','none'):
                comparisons.append((v+' past-'+w,[(v,'past',1),(v,w,-1)]))
        for a,b in [('A','M'),('M','N'),('A','N')]:
            for w in ('matched','full','cohort'):
                comparisons.append((f'{a}-{b} past-'+w,[(a,'past',1),(a,w,-1),(b,'past',-1),(b,w,1)]))
        for a,b in [('A','M'),('M','N'),('A','N')]:
            for w in ('full','past','matched','none','example'):
                comparisons.append((f'{a}-{b} '+w,[(a,w,1),(b,w,-1)]))
    else:
        for v in arms:comparisons.append((v,[(v,'diag',1)]))
        for a,b in [('A','M'),('M','N'),('A','N')]:comparisons.append((a+'-'+b,[(a,'diag',1),(b,'diag',-1)]))
    effects=[]
    for label,terms in comparisons:
        idx=[(cols.index((v,c)),s)for v,c,s in terms]
        diff=sum(z[j]*s for j,s in idx)
        byorder={k:sum(x[j]*s for j,s in idx)for k,x in points.items()}
        if rep is not None:bounds=np.quantile(sum(rep[:,j,:]*s for j,s in idx),[.025,.975],axis=0)
        for m,metric in enumerate(metrics):
            effect=dict(**prefix,contrast=label,metric=metric,delta=diff[m],lo=bounds[0,m]if rep is not None else '',
                        hi=bounds[1,m]if rep is not None else '')
            effect.update({'order'+o:r[m]for o,r in byorder.items()})
            effects.append(effect)
    return means,effects,detail
def run(b,ds,orders):
    st.test();sg.test()
    raw=[];obs=[];fees=[];checks=[]
    assert b in ('7','1')and (orders=='0'if ds=='ste'else orders in ('1','12345'))
    for o in orders:
        r,s,z,c=case('olmo'+b,ds,o)
        raw.extend(r);obs.extend(s);fees.extend(z);checks.extend(c)
        print('checked',b,ds,o,len(r),len(s),flush=True)
    draws=distribution(ds,raw)
    tables=dict(cases=raw,cycles=obs,fees=fees,checks=checks)
    for name,rows in [('display',obs),('final',raw),('earlier',[r for r in raw if r['at']<(3 if ds=='ste'else 7)]),('latest',[r for r in raw if r['at']==(3 if ds=='ste'else 7)]),('both',[r for r in raw if r['both']]),
                      ('distinct_both',[r for r in raw if r['both']and not r['same']])]:
        means,effects,detail=aggregate(ds,orders,name,rows,OBSERVATIONS if name=='display'else METRICS,draws)
        tables[name+'_means']=means;tables[name+'_effects']=effects;tables[name+'_detail']=detail
    out=OUT/b/ds/orders;out.mkdir(exist_ok=False,parents=True)
    fees={k:write(out/(k+'.csv'),v)for k,v in tables.items()if v}
    print('verified',put(out/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],tables=fees,
        pins={p.name:sha(p)for p in (Path(__file__),Path(reader.__file__),Path(sg.__file__),Path(st.__file__),src.DOC)})))
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])

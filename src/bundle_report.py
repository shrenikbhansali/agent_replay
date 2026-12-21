"""Exact coverage by every possible start and independent checks of the sampled execution."""
import sys,json,math,csv
from collections import defaultdict,Counter
import numpy as np
from bundle_plan import read,ARMS,prep,old_prep,dumpcsv,load,go,plan,coupled
def coverage(log,need):
    n=len(log);overlap=len(need.intersection(log))
    return [n,float(overlap==len(need)),float(overlap>0),overlap/max(1,len(need))]
def measure(row,need):
    pair=row['anchors'];cycle=row['cycle'];H=row['hit']
    n=len(cycle)+2
    goal=np.arange(n)==H
    spec=(pair,cycle)
    evidence={a:Counter()for a in ['forward','reverse']}
    vals={}
    for d,label in [(1,'forward'),(-1,'reverse')]:
        allcases=[]
        for j in [0,1]:
            for start in range(n-2):
                log=go(spec,j,d,start,goal)
                allcases.append(coverage(log,need))
                evidence[label][(len(log),None)]+=1
                evidence[label].update((len(log),i)for i in log)
        vals[label]=np.mean(allcases,0)
    assert evidence['forward']==evidence['reverse']
    assert row['log']==coupled(spec,row['sample'],goal)
    other=len(need-{H})
    def check(f,b):
        assert abs(f[0]-b[0])<1.e-8 and abs(f[3]-b[3])<1.e-8
        if other<2:assert abs(f[1]-b[1])<1.e-8
        if len(need)==2 and other==2:assert abs((f[1]-b[1])+(f[2]-b[2]))<1e-8
    check(*vals.values())
    draw={label:np.mean([coverage(row['log'][label+j],need)for j in '01'],0)for label in vals}
    check(*draw.values())
    return vals,draw,other

COLUMNS=['calls','covered','any','fraction']
MORE=['eq','local','valid','inp','generated','ended']
def outcomes(m,only):
    dst=prep(m)
    manifest=load(dst/'manifest.json')
    if only:assert manifest==plan(m)[0]
    truth=read('answers')
    base=load(old_prep(m)/'manifest.json')
    old={v['i']:v for v in base}
    metric=COLUMNS if only else COLUMNS+MORE
    if not only:
        def results(d):
            with (d/(m+'_executions.csv')).open() as f:
                return {(int(r['i']),r['arm']):r for r in csv.DictReader(f)}
        current=results(dst)
        other=results(old_prep(m))
        assert len(current)==4*len(manifest)and len(other)==8*len(base)
    rows=[];starts=0
    for row in manifest:
        i=row['i'];db=row['db']
        need=set(truth[str(i)]['relations'])
        exact,draw,extra=measure(row,need)
        starts+=4*len(row['cycle'])
        info=dict(i=i,db=db,n=len(need),outside=extra,n_tools=len(row['cycle'])+2)
        if only:
            for key,z in exact.items():rows.append(dict(**info,arm=key,**dict(zip(COLUMNS,z))))
        else:
            for a,z in draw.items():
                add=[]
                for j in '01':
                    result=current[i,a+j]
                    assert result['key']==row['key'][a+j]
                    assert result['db']==db and result['oracle']==other[i,'cycle']['oracle']
                    add.append([float(result[k])for k in MORE])
                rows.append(dict(**info,arm=a,**dict(zip(COLUMNS,z)),**dict(zip(MORE,np.mean(add,0)))))
        for a in ('cycle','reverse','greedy','pending','trade','full','uniform','one'):
            log=old[i]['log'][a]
            values=coverage(log,need)
            if not only:values.extend(float(other[i,a][k])for k in MORE)
            rows.append(dict(**info,arm='old_'+a,**dict(zip(metric,values))))
    print('checked',m,len(rows),starts,'latent paths')
    stem='expect' if only else 'execute'
    dumpcsv(dst/f'{stem}_rows.csv',rows)
    summarize(rows,dst,stem,metric)
def summarize(rows,dst,stem,keys):
    aggregate=[];detail=[];contrasts=[]
    rng=np.random.default_rng(260)
    for group,condition in [('all',lambda x:True),('outside',lambda x:x['outside']>=2),
             ('two',lambda x:x['n']==x['outside']==2),('single',lambda x:x['outside']<2)]:
        bydb=defaultdict(lambda:defaultdict(list))
        for row in rows:
            if condition(row):bydb[row['arm']][row['db']].append([row[k]for k in keys])
        cells={}
        for a,d in bydb.items():
            units=[]
            for db in sorted(d):
                mu=np.mean(d[db],0)
                detail.append(dict(group=group,arm=a,db=db,n=len(d[db]),**dict(zip(keys,mu))))
                units.append(mu)
            cells[a]=np.array(units)
            aggregate.append(dict(group=group,arm=a,dbs=len(units),n=sum(map(len,d.values())),**dict(zip(keys,np.mean(units,0)))))
        n=len(cells['forward'])
        tot=sum(map(len,bydb['forward'].values()))
        weights=rng.multinomial(n,[1/n]*n,size=8000)/n
        for a,b in [('forward',other)for other in cells if other!='forward']:
            dx=cells[a]-cells[b]
            lo,hi=np.quantile(weights@dx,[.025,.975],axis=0)
            for j,key in enumerate(keys):
                x=dict(group=group,metric=key,dbs=n,n=tot,target=a,reference=b,
                    mean=cells[a][:,j].mean(),base=cells[b][:,j].mean(),delta=dx[:,j].mean(),lo=lo[j],hi=hi[j])
                contrasts.append(x)
                if b=='reverse' and group in ('all','outside','two')and key in ('covered','any','eq','local'):
                    print(stem,group,n,tot,key,*(round(x[k],5)for k in ['mean','base','delta','lo','hi']))
    for name,table in [('aggregate',aggregate),('contrasts',contrasts),('databases',detail)]:dumpcsv(dst/f'{stem}_{name}.csv',table)
if __name__=='__main__':outcomes('olmo7','coverage'in sys.argv)

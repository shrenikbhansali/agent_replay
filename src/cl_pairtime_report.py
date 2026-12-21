"""End, worst and random-cycle performance after equal-example replay."""
from cl_pairtime import *
from cl_address import load
from cl_delta_report import grouped,save
from cl_consolidate_report import directories
import csv,argparse
@lru_cache(None)
def warm(m,s):
    p=directories(m,s,'warm')
    x=load(p/'complete.json')
    assert x['adapter']==sha(p/'adapter/adapter_model.safetensors')
    y=load(p/'answers.json')
    assert x['eval']['sha']==sha(p/'answers.json')
    return p,{(v['i'],v['style'],v['rule']):v for v in assess(s,'warm',y['words'])}
def raw(f,n):
    x=load(f)
    assert len(x['words'])==len(x['ids'])==n and all(0<len(v)<=48 for v in x['ids'])
    return x['words']
def verify(m,s,k):
    p=loc(m,s,k)
    d=load(p/'complete.json')
    par,old=warm(m,s)
    assert d['population']==POP and d['source']==SHA
    assert (m,s,k)==tuple(d[u]for u in ('model','seed','method'))
    assert all(sha(p/'code'/q)==a for q,a in load(p/'hashes.json').items())
    assert d['parent']==par.name and d['parent_sha']==sha(par/'complete.json')
    assert d['reload']<.2 and d['adapter']==sha(p/'adapter/adapter_model.safetensors')
    trace=p/'curve.npy';v=np.load(trace)
    assert d['curve']==sha(trace)and np.isfinite(v).all()and v.shape==(N,2)
    card=load(checkfile(s))
    train=d['train']
    assert d['spec']==card['specs'][k]and d['plan']==sha(checkfile(s))
    series=history(s,k)
    assert fp(series)==d['spec']['sha']==train['fp']
    schedule=make(s)[1]
    assert d['spec']['assignment']==fp([int(keep(k,x))for x in schedule])
    if k in MATCHED:assert card['multiset']==fp(sorted(Counter(series).items()))
    exposures=exposure(s,k)
    assert fp(exposures)==d['spec']['exposure']
    assert train['tokens']==d['counts']['train']==sum(card['tokens'])
    assert train['pad']==d['counts']['train_padded']==B*sum(card['widths'])
    assert train['batches']==d['counts']['steps']==N
    assert train['rows']==N*B
    ev=d['eval'];test=tests(s)
    assert fp(test)==card['test']==ev['items']and ev['reference']==fp(references(s,k))
    assert ev['prompt']==fp([r['text']for r in test]) and ev['sha']==sha(p/'answers.json')
    ans=raw(p/'answers.json',len(test))
    assert means(s,k,ans)==ev['scores']
    rows=list(assess(s,k,ans))
    extra=[]
    stats=[ev['stats']]
    for j in range(1,CYCLES):
        control=d['early'][str(j)]
        f=p/f'cycle_{j}.json'
        assert sha(f)==control['sha']
        extra.append(raw(f,256))
        stats.append(control['stats'])
    extra.append([y for x,y in zip(test,ans,strict=True)if x['style']=='familiar'and x['view']=='edited'])
    assert fp(horizon(s))==card['horizon']and len(extra[-1])==256
    matrix=np.array([measure_path(s,o)for o in extra])
    assert matrix.shape==(CYCLES,256)
    assert matrix[-1].tolist()==[r['E']for r in rows if r['style']=='familiar'and r['rule']=='direct']
    counts=matrix.mean(1)
    context=dict(model=m,seed=s,method=k)
    cost=dict(**context,job=p.name,elapsed=d['total_s'],fit_seconds=d['train_s'],probe_seconds=d['check_s']+ev['seconds'],
              answers=sum(t['rows']for t in stats),truncated=sum(t['truncated']for t in stats),
              target_tokens=train['scored'],peak=d['peak_mib'],**d['counts'])
    trends=[]
    xmap={u['i']:u for u in horizon(s)}
    assert len(xmap)==256
    for i,t in enumerate(horizon(s)):
        q=parse(t['text'])[0];alltimes=exposures[q]
        for j in range(CYCLES):
            times=[v for v in alltimes if v<(j+1)*SPAN]
            age=(j+1)*SPAN-1-max(times)if times else -1
            trends.append(dict(**context,i=t['i'],cycle=j+1,correct=matrix[j,i],answer=extra[j][i],truth=t['y'],age=age,
               observed=len(times),newest=int((age>=0)and(age<SPAN)),seen=int(bool(times))))
    extras={'anytime':counts.mean(),'least':counts.min(),'first':counts[0],'end':counts[-1]}
    for item in rows:
        item.update(context)
        u=old[item['i'],item['style'],item['rule']]
        item.update(lost_E=u['E']*(1-item['E']),old_ok_new_fail=u['D']*u['A']*u['replay']*u['E']*item['basic_fail'])
    return rows,cost,trends,extras
def collect(m,seeds=SEEDS,methods=KIND,label=''):
    out=DEST/('pairtime_'+m+label)
    paths=[];rows=[];expense=[];anytime=[]
    for s in seeds:
        for k in methods:
            items,cost,results,extras=verify(m,s,k)
            rows.extend(items);paths.extend(results);expense.append(cost)
            anytime.append(dict(model=m,seed=s,method=k,**extras))
            print('audited',s,k,cost['truncated'],[round(100*e,2)for e in extras.values()],flush=True)
        for t in ('target_tokens','train','train_padded','steps'):
            assert len({q[t]for q in expense if q['seed']==s})==1,t
    for name,q in [('cost',expense),('paths',paths),('items',rows),('anytime',anytime)]:save(out/(name+'.csv'),q)
    fields=['model','method','style','rule']
    keys=[k for k in rows[0]if k not in ['i','category','slot','seed',*fields]]
    for name,extra in [('rates',[]),('relation',['category']),('position',['slot'])]:
        split=list(grouped(rows,fields+extra+['seed'],keys))
        avg=list(grouped(split,fields+extra,keys,True))
        save(out/(name+'.csv'),split);save(out/(name+'_means.csv'),avg)
        if not extra:
            stats=split
            for r in avg:
                if r['style']=='familiar'and r['rule']=='direct':
                    print(r['method'],*[round(r[x]*100,2)for x in ('D','A','replay','E','F','J','both_assignments','old_ok_new_fail')])
    d=['model','method']
    for name,group in [('history',['cycle']),('seen',['cycle','seen']),('recent',['cycle','newest']),('exposures',['cycle','observed'])]:
        bysplit=list(grouped(paths,d+group+['seed'],['correct']))
        save(out/(name+'.csv'),bysplit)
        save(out/(name+'_means.csv'),list(grouped(bysplit,d+group,['correct'],True)))
    save(out/'anytime_means.csv',list(grouped(anytime,d,list(extras),True)))
    for name,data,cols,values in [('effects',stats,fields,keys),('anytime_effects',anytime,d,list(extras))]:
        pairs=[]
        ix={tuple(r[t]for t in cols+['seed']):r for r in data}
        for a in data:
            for k in methods:
                row={t:a[t]for t in cols+['seed']};row['method']=k
                b=ix[tuple(row[t]for t in cols+['seed'])]
                pairs.append(dict(**{t:a[t]for t in cols+['seed']},base=k,**{t:a[t]-b[t]for t in values}))
        save(out/(name+'.csv'),pairs)
        save(out/(name+'_means.csv'),list(grouped(pairs,cols+['base'],values,True)))
    print('checked',len(expense),'histories',sum(x['answers']for x in expense),'answers',sum(x['truncated']for x in expense),'truncated')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('model',nargs='?',default='olmo1')
    a.add_argument('--pilot',action='store_true')
    p=a.parse_args()
    if p.pilot:collect(p.model,(11,),('at0',),'_pilot')
    else:collect(p.model)


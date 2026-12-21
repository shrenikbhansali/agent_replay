"""CPU reconstruction of each self-taught prompt, annotation audit and paired deployment effects."""
from cl_after import *
from cl_after_check import request_only
from cl_cube_eval import argfull,behavior,arrays,CASES,BLOCKS,M,population,indexset
from cl_delta_report import endpoint,save,grouped,DEST
import csv,argparse
from functools import lru_cache

def entry(ds,m,s,k):
    f,=ROOT.glob(f'runs/after_{ds}_{m}_{s}_{k}_*/complete.json')
    v=load(f);p=f.parent;ref=source(ds,m,s,'other')
    assert (v['ds'],v['model'],v['seed'],v['method'])==(ds,m,s,k)
    assert v['parent']==ref.name and v['parent_hash']==sha(ref/'complete.json')
    assert all(sha(p/'code'/k)==h for k,h in load(p/'hashes.json').items())
    return p,v

def investigate(ds,m,s):
    p,v=entry(ds,m,s,'cache')
    d=feed(ds,s)
    assert d==request_only(ds,s)
    a=design_for(d,ds,s)
    assert fp(d)==v['feed']and fp(a['panels'].tolist())==v['panels']
    assert sha(p/'cache.npz')==v['cache_sha']
    with np.load(p/'cache.npz')as o:c=dict(o)
    audit=queries(ds,s,d,a,c)
    assert set(audit)==set(c)==set(v['queries'])
    for key,t in audit.items():
        assert fp(t)==v['queries'][key]['fp']and len(t)==v['queries'][key]['rows']
        assert c[key].shape==(len(t),3)and np.isfinite(c[key]).all()
    assert v['counts']['steps']==v['counts']['train']==0
    assert v['counts']['eval']==sum(x['tokens']for x in v['queries'].values())
    truth=load(FEED/f'{ds}_{s}_oracle.json')
    known=np.array(truth['keys']);usual=np.array(truth['usual'])
    pos=np.arange(len(known))
    seen=np.array([t['uid']for t in d['items']])
    assert len(set(seen))==len(known)==PEOPLE
    ann={x[0]:x for x in data(ds,s,'new','test')}
    for i,t in enumerate(d['items']):
        x=ann[t['uid']]
        assert x[1]==t['text']and default(x)==usual[i]and wording(x[2]['labels'][x[3]])==d['catalog'][t['service']][known[i]]
    sel,scores=aggregate(c['panels'],d,a)
    y=c['blank'].argmax(1)
    z=c['panels'].reshape(PEOPLE,-1,3).argmax(-1)
    tied=(z==y[:,None]).all(1)
    panel=a['panels']
    target_panels=np.any(panel==known[:,None,None],-1)
    live=np.all((z.reshape(PEOPLE,-1,3)==y[:,None,None])|~target_panels[:,:,None],axis=(1,2))
    u=np.eye(3)[c['panels'].argmax(1)]
    hard_check=pool(estimate('code3',u.reshape(-1,3,3)),a)
    assert np.max(abs(hard_check-scores['hard']))<1e-9
    stats=[]
    for i in range(PEOPLE):
        stats.append(dict(ds=ds,seed=s,uid=seen[i],group=ann[seen[i]][2]['group'],size=panel.shape[1]*4-1,known=known[i],
            default=usual[i],prediction=y[i],right=int(y[i]==usual[i]),same=int(tied[i]),matched_stale=int(live[i]),
            stale=int(live[i]and y[i]==usual[i]),**{k+'_at':x[i]for k,x in sel.items()},**{k:int(x[i]==known[i])for k,x in sel.items()},
            contrast=scores['inverse'][i,known[i]],margin=float(gap(scores['inverse'])[i])))
    return p,v,d,a,c,truth,stats
def fit(ds,m,s,k,cache):
    cp,h,d,a,c,truth,stats=cache
    p,v=entry(ds,m,s,k)
    assert cp.name==v['cache']and sha(cp/'complete.json')==v['cache_hash']
    assert v['panels']==h['panels']and v['feed']==h['feed']and load(cp/'hashes.json')==load(p/'hashes.json')
    assert sha(p/'adapter/adapter_model.safetensors')==v['adapter']
    assert sha(p/'curve.npy')==v['curve']
    loss=np.load(p/'curve.npy')
    assert loss.shape==(STEPS,2)and np.isfinite(loss).all()
    assert v['counts']['steps']==STEPS and v['counts']['train']==v['train']['tokens']
    assert v['requires']==needed(k)
    small={q:c[q]for q in needed(k)}
    rows=lessons(ds,s,d,a,small,k,truth['keys']if k=='oracle'else None)
    assert fp(rows)==v['train']['fp']and v['train']['rows']==len(rows)==STEPS*B
    if k in ('greedy','cad'):
        small['extra']=small['extra'].copy()
        small['extra'][1::3]=1000
        small['extra'][2::3]=-1000
        assert lessons(ds,s,d,a,small,k,None)==rows
    if k in ('inverse','rotation','cad','greedy'):
        assert [x[0]for x in rows]==[x[0]for x in lessons(ds,s,d,a,c,'inverse')]
    if k not in GENERATED:
        mapx={x[0]:x for x in data(ds,s,'new','test')}
        ann=defaultdict(list);selected=defaultdict(set)
        for prompt0,y0,uid,role,view in rows:
            x=mapx[uid]
            keys,values=inspect_prompt(prompt0)[1:3]
            names=list(map(wording,x[2]['labels']))
            board=[(names.index(name),j)for name,j in zip(keys,values,strict=True)]
            assert prompt0==prompt(x,role,board)
            ann[view].append(y0==act(x,role,board))
            if view=='changed':
                selected[uid].add(x[3]in dict(board))
        right={key:float(np.mean(vals))for key,vals in ann.items()}
        key_coverage=np.mean([True in x for x in selected.values()])
    else:
        right=dict.fromkeys(['blank','changed','other','review'],float('nan'));key_coverage=float('nan')
    zpath=p/'decisions.npz'
    assert sha(zpath)==v['decisions']
    with np.load(zpath)as o:z=dict(o)
    assert set(z)==set(v['queries'])==set(COHORTS)|{'blank',*BLOCKS}
    assert all(np.isfinite(q).all() for q in z.values())
    to_eval=sum(q['tokens']for q in v['queries'].values())
    assert 0<v['counts']['eval']-to_eval<512*B
    for q,t in v['queries'].items():
        assert t['fp']==verify_fp(ds,s)[q]
        if q in COHORTS:assert z[q].shape==(H,5,3)
        else:assert z[q].shape==(CASES,1 if q=='blank'else M,3)
    assert v['population']==verify_fp(ds,s)['pop']
    calls=tokens=0
    for part in needed(k):
        e=h['queries'][part]
        single=part=='extra'and k!='rotation'
        calls+=e['rows']//3 if single else e['rows']
        tokens+=e['once']if single else e['tokens']
    return z,dict(path=p.name,cache=cp.name,queries=calls,tokens=tokens,train_rows=len(rows),train_tokens=v['train']['tokens'],
            measured_seconds=v['total_s'],fit_seconds=v['train_s'],peak=v['peak_mib'],key_covered=key_coverage,
            **{'valid_'+t:right[t]for t in ('blank','changed','other','review')})
@lru_cache(None)
def verify_fp(ds,s):
    out=indexset(ds,s)
    for c in COHORTS:out[c]=fp([(q,0,*etc)for q,y,*etc in probes(ds,s,c)])
    return out


def pre(ds,m,s):
    from cl_cube_report import read,calc
    from cl_recovery_score import decide
    from cl_recovery_report import find_path
    q,cut,lex,details,_=read(ds,m,s,'other')
    d,p=calc(q,cut,lex)
    old=source(ds,m,s,'other')
    z={c:endpoint(old,c)for c in COHORTS}
    before={c:v[0]for c,v in z.items()};truth={c:v[1]for c,v in z.items()}
    base={**before,**{k:q[k]for k in ('blank',*BLOCKS)}}
    predictions={}
    box=find_path(ds,m,s,'other')
    for h in COHORTS:
        info=inputs(ds,s,h)
        with np.load(box/f'{h}.npz')as obj:res=dict(obj)
        predictions[h]=decide(info,res)[0]
    alt={k:{**{c:np.eye(3)[predictions[c][k]]for c in COHORTS},'blank':base['blank'],
            **{t:np.eye(3)[p[k][:,i]]for i,t in enumerate(BLOCKS)}}for k in ['inv3','rot','direct']}
    return dict(before=base,**alt),truth,details,z
def score(z,y,details):
    measures={}
    for c in COHORTS:
        rates=indicators(z[c],y[c])
        rates['hold']=rates['review']&rates['irrelevant']
        for h,t in rates.items():measures[c+'_'+h]=t
    out=behavior(z['blank'][:,0].argmax(-1),argfull(z),details)
    for h,t in out.items():measures['cube_'+h]=t
    return measures
def collect(m,sets,seeds,arms,label='',cache_only=False):
    directory=DEST/f'after_{m}{label}'
    scores=[];samples=[];effects=[];audit=[];resources=[];cachecost=[];keyrates=[];individual=[]
    for ds,s in product(sets,seeds):
        common=dict(ds=ds,model=m,seed=s)
        cache=investigate(ds,m,s)
        cp,h,_,_,_,_,rows=cache
        audit.extend(rows);cachecost.append(dict(**common,path=cp.name,seconds=h['total_s'],**h['counts']))
        for part in ('all','same','matched_stale','stale'):
            group=[r for r in rows if part=='all'or r[part]]
            if not group:continue
            keyrates.append(dict(**common,group=part,users=len(group),fraction=len(group)/PEOPLE,**{q:np.mean([r[q]for r in group])for q in ('inverse','hard','prob','lexical','random','right','margin')}))
        if cache_only:continue
        preds,y,details,memo=pre(ds,m,s)
        for k in arms:
            z,v=fit(ds,m,s,k,cache)
            resources.append(dict(**common,method=k,**v));preds[k]=z
        rates={k:score(v,y,details)for k,v in preds.items()}
        for k,stats in rates.items():
            savekeys=tuple(stats);point={name:float(np.mean(t))for name,t in stats.items()}
            scores.append(dict(**common,method=k,**point))
            print('verified',ds,s,k,*[round(100*point[q],2)for q in ['new_all5','new_ordinary','new_hold','old_all5','cube_J244']],flush=True)
            for parent in ['before','inverse','inv3']:
                if parent not in rates or k==parent:continue
                diffs={h:float(np.mean(t))-point[h]for h,t in rates[parent].items()}
                effects.append(dict(**common,method=parent,base=k,**diffs))
            for c in COHORTS:
                for i,uid in enumerate(memo[c][2]):
                    g=y[c][i];pred=preds[k][c][i].argmax(1)
                    individual.append(dict(**common,method=k,cohort=c,uid=uid,
                        **{name:int(pred[j])for j,name in enumerate(VIEWS)},usual=int(g[0]),edited=int(g[2]),
                        J5=int(stats[c+'_all5'][i]),hold=int(stats[c+'_hold'][i]),F=int(stats[c+'_F'][i])))
            for i,t in enumerate(population(ds,s)):
                entered=dict(**common,method=k,uid=t['uid'],group=t['group'])
                for h in ('J5','J244','F81','U81','V81','always_default','mixed'):
                    entered[h]=int(stats['cube_'+h][i])
                samples.append(entered)
        print('done',cp.name,len(preds),flush=True)
    save(directory/'panels.csv',audit);save(directory/'cache.csv',cachecost);save(directory/'by_key.csv',keyrates)
    save(directory/'key_means.csv',list(grouped(keyrates,['model','ds','group'],list(keyrates[0])[4:],True)))
    if not cache_only:
        save(directory/'cost.csv',resources)
        save(directory/'cost_means.csv',list(grouped(resources,['model','ds','method'],list(resources[0])[6:],True)))
        save(directory/'cases.csv',individual);save(directory/'holdout.csv',samples)
        save(directory/'seeds.csv',scores)
        save(directory/'means.csv',list(grouped(scores,['model','ds','method'],savekeys,True)))
        save(directory/'effects.csv',effects)
        save(directory/'diff.csv',list(grouped(effects,['model','ds','method','base'],savekeys,True)))
    print('verified',len(audit),'feed requests,',len(resources),'repairs,',len(individual),'matched and',len(samples),'exhaustive settings',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',default='olmo1',nargs='?');p.add_argument('--arms',nargs='+',choices=AFTER,default=AFTER)
    p.add_argument('--ds',nargs='+',choices=DSETS,default=DSETS);p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--label',default='');p.add_argument('--cache',action='store_true')
    a=p.parse_args()
    if a.cache or (a.seeds,a.ds,a.arms)!=(SEEDS,DSETS,AFTER):assert a.label
    collect(a.model,a.ds,a.seeds,a.arms,a.label,a.cache)


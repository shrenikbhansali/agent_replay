"""Reproduce direct behavior, marginal fits, candidate decoders and schedule effects."""
from cl_cube_eval import *
from cl_delta_report import save,grouped,endpoint,DEST
from cl_recovery_report import verify as verify144,find_path
from cl_recovery_score import decide
from collections import defaultdict
import argparse

@lru_cache(None)
def blueprint(ds,s):
    tab=population(ds,s)
    masked=[r['fixed'][j]for j in (0,1) for r in tab]
    return arrays(tab),indexset(ds,s),overlap(masked),inputs(ds,s,'new')

def read(ds,m,s,k):
    details,fps,lex,info=blueprint(ds,s)
    ref=source(ds,m,s,k)
    f,=ROOT.glob(f'runs/cube_{ds}_{m}_{s}_{k}_*/complete.json')
    r=load(f);path=f.parent
    assert r['model']==m and r['ds']==ds and r['task']==k and r['seed']==s
    assert r['parent']==ref.name and r['parent_hash']==sha(ref/'complete.json')
    assert all(sha(path/'code'/a)==v for a,v in load(path/'hashes.json').items())
    assert r['counts']['train']==r['counts']['steps']==0
    assert r['population']==fps['pop']and r['settings']==CASES*(1+3*M)
    assert sha(path/'queries.npz')==r['sha']
    with np.load(path/'queries.npz')as z:q=dict(z)
    for h,stat in r['queries'].items():
        assert stat['fp']==fps[h]and q[h].shape==(CASES,1 if h=='blank'else M,3)
    assert all(np.isfinite(v).all()for v in q.values())
    raw,_,_=endpoint(ref,'new')
    assert r['reload']==np.max(abs(raw-q['check']))<=.3
    assert r['switches']==(raw.argmax(2)!=q['check'].argmax(2)).sum()
    p=find_path(ds,m,s,k)
    earlier,*_=verify144(p,ref,'new',info)
    _,a,_,_=decide(info,earlier)
    cuts={h:a[h]['cutoff']for h in (*NAMES[2:],'corr3','corr9')}
    assert all(np.isfinite(x)for x in cuts.values())
    record=dict(path=path.name,settings=r['settings'],calibration=p.name,reload=r['reload'],flips=r['switches'],seconds=r['total_s'],
          peak_mib=r['peak_mib'],**r['counts'])
    return q,cuts,lex,details,record

def expand(cases,ctx,rates):
    for i,r in enumerate(cases):yield dict(**r,**ctx,**{h:float(v[i]) for h,v in rates.items()})

def cases_one(ds,m,s,k):
    q,cuts,lex,details,cost=read(ds,m,s,k)
    base=dict(model=m,ds=ds,seed=s,task=k)
    phase=calendar(k,ds,s)
    subjects=[dict(**base,uid=r['uid'],group=r['group'],number=r['number'],slot=r['slot'],phase=phase[r['group']])for r in population(ds,s)]
    d,p=calc(q,cuts,lex)
    scores=[];functions=[];criteria=[];constant=[];conditional=[]
    direct=behavior(d,p['original'],details)
    for rule,calls in zip(NAMES,CALLS,strict=True):
        outcomes=behavior(d,p[rule],details)
        scores.extend(expand(subjects,dict(rule=rule),outcomes))
        criteria.append(dict(**base,rule=rule,cutoff=cuts.get(rule,''),calls=calls))
    col,blank=details[:2]
    weights={}
    for board,kind in product(BLOCKS,('full','code3','code9')):
        r=functionals(q[board],kind,col,blank,board=='match')
        goal={'match':'F81','other':'U81','review':'V81'}[board]
        assert np.array_equal(r['exact'],direct[goal])
        functions.extend(expand(subjects,dict(board=board,fit=kind),r))
        if board=='match':
            weights[kind]=fit(q[board],kind)[3]
    hard=direct['always_default']
    j=lex[:CASES].argmax(1)
    for i,b in enumerate(subjects):
        constant.append(dict(**b,always_default=int(hard[i]),d_same=int(d[i]==blank[i]),
            stale_pair=int(direct['stale'][i]==1.0),constant=int(direct['constant'][i]),
            lexical=int(j[i]==col[i]),lex_chosen=j[i],**{a+'_chosen':v[i].argmax() for a,v in weights.items()},
            **{a:int(v[i].argmax()==col[i]) for a,v in weights.items()}))
    return dict(**base,**cost),scores,functions,criteria,constant

def cond(rows):
    fields=['model','ds','task']
    summary=[]
    for prefix in [fields,fields+['seed']]:
        cells=defaultdict(list)
        for r in rows:cells[tuple(r[k]for k in prefix)].append(r)
        for key,values in cells.items():
            for subset in ('all','always_default','constant','stale_pair'):
                a=[r for r in values if subset=='all'or r[subset]]
                if not a:continue
                out=dict(zip(prefix,key))
                if 'seed'not in out:out['seed']='all'
                ct=np.bincount([r['slot']for r in a],minlength=4)
                summary.append(dict(**out,subset=subset,n=len(a),total=len(values),freq=len(a)/len(values),majority=ct.max()/ct.sum(),
                  base_chance_sq=((ct/ct.sum())**2).sum(),**{'p'+str(j):v/ct.sum()for j,v in enumerate(ct)},
                  **{u:np.mean([r[u]for r in a])for u in ('full','code3','code9','lexical','d_same')}))
    return summary

def per_task(ds,m,s,tasks):
    scores=[];functions=[];costs=[];criteria=[];const=[]
    for k in tasks:
        cost,v,f,cut,h=cases_one(ds,m,s,k)
        costs.append(cost);scores+=v;functions+=f;criteria+=cut;const+=h
    cols=['model','ds','seed','task']
    keys=list(scores[0])[10:]
    assert keys[0]=='D'
    fkeys=list(functions[0])[11:]
    assert fkeys[0]=='accuracy'
    rates=list(grouped(scores,cols+['rule'],keys))
    positions=list(grouped(scores,cols+['rule','slot'],keys))
    diagnostics=list(grouped(functions,cols+['board','fit'],fkeys))
    for d in diagnostics:d['ratio']=1-d['error_E']/max(d['assignment_E'],1.e-14)
    assert all(d['n_runs']==CASES for d in rates+diagnostics)
    by={(r['task'],r['rule']):r for r in rates}
    effects=[]
    def contrast(a,b,name):
        return dict(model=m,ds=ds,seed=s,task=a[0],rule=a[1],other=b[0],baseline=b[1],kind=name,
                    **{h:by[a][h]-by[b][h]for h in keys})
    for k,v in by:
        for base in ['original','direct','two','rot','prob3','lex']:
            if base!=v:effects.append(contrast((k,v),(k,base),'decision'))
        if k=='other':
            for l in ('empty','warm','mixed'):
                if (l,v) in by:effects.append(contrast((k,v),(l,v),'history'))
    calendar_rows=[];moved=[]
    if all('sched'+str(i)in tasks for i in range(5)):
        b=[v for v in scores if v['phase']>=0]
        rows=list(grouped(b,cols[:3]+['phase','rule'],keys))
        assert all(r['n_runs']==CASES for r in rows)
        clock={(r['phase'],r['rule']):r for r in rows}
        for k in NAMES:
            first=[clock[i,k]for i in range(4)]
            for h in keys:
                assert np.isclose(np.mean([r[h]for r in first]),np.mean([by['sched'+str(i),k][h]for i in range(4)]))
            def record(name,fun):
                return dict(model=m,ds=ds,seed=s,rule=k,contrast=name,**{v:fun(v)for v in keys})
            moved.append(record('early-late',lambda h:first[0][h]-first[3][h]))
            moved.append(record('interleaved-blocked',lambda h:by['sched4',k][h]-np.mean([q[h]for q in first])))
        calendar_rows=rows
    print(ds,s,'verified',len(costs),'grids',flush=True)
    return dict(cost=costs,criteria=criteria,subjects=const,outputs=scores,functions=functions,
                rates=rates,position=positions,stats=diagnostics,effects=effects,phases=calendar_rows,timing=moved),keys,fkeys


def collect(m='olmo1',tasks=None,sets=DSETS,seeds=SEEDS,label=''):
    if tasks is None:tasks=CUBEARMS if m=='olmo1'else TASKS
    dest=DEST/('cube_'+m+label)
    output=defaultdict(list)
    for ds,s in product(sets,seeds):
        items,keys,fkeys=per_task(ds,m,s,tasks)
        for field,rows in items.items():output[field].extend(rows)
    output['conditional']=cond(output['subjects'])
    for k,v in output.items():
        if v:save(dest/(k+'.csv'),v)
    for k,cols in [
       ('rates',['task','rule']),('stats',['task','board','fit']),('position',['task','slot','rule']),
       ('effects',['task','rule','other','baseline','kind']),('phases',['rule','phase']),('timing',['rule','contrast'])]:
        if not output[k]:continue
        avg=list(grouped(output[k],['model','ds',*cols],fkeys+['ratio']if k=='stats'else keys,True))
        assert all(r['n_runs']==len(seeds)for r in avg)
        save(dest/(k+'_means.csv'),avg)
        if k=='rates':
            for r in avg:
                if r['task']in ('other','empty','warm')and (r['task']=='other'or r['rule']=='original'):
                    print(r['ds'],r['task'],r['rule'],*[round(r[h]*100,1)for h in ('D','F2','mean_F','F81','always_default','J5','mean_J','J244')])
    for v in output['conditional']:
        if v['seed']=='all'and v['task']=='other'and v['subset']=='always_default':
            print(v['ds'],'always default',v['n'],'keys',*[round(v[h]*100,1)for h in ('full','code3','code9','lexical','majority')])
    print('verified',len(output['cost']),'histories',len(output['subjects']),'requests',
          sum(r['settings']for r in output['cost']),'decisions')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='olmo1')
    p.add_argument('--trial',action='store_true');a=p.parse_args()
    if a.trial:collect(a.model,('other',),('clinc',),(11,),'_trial')
    else:collect(a.model)


"""Analyze published evaluations. Never use task metadata for prediction.

Axes of a cell are paired fits x starts x deployments x outcomes.
Export anonymized paired outcomes, fit receipts and uncertainty intervals.
"""
import sqlite3,os,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from bxproof import tasks,confirm,freeze,load,sha,ROOT
from trace499 import hx
import eval1202 as u
from eval1202 import e,w,OUT
import report1198 as r
from intervals1168 import Paired
VIEWS=('none','cue')
COLUMNS=r.COLUMNS
REG=e.REG
def indices(values):
    keys=sorted(set(values))
    return [keys.index(v) for v in values]
def subgroup(env,panel):
    raw=e.members(env,panel)
    if env=='alf':
        desc=list(map(e.alf.parts,raw))
        family=[x[0]for x in desc]
        groups=indices([x[1]for x in desc])
        if panel!='fixture':assert len(set(family))==6
        other={'family':family}
    else:
        if panel=='fixture':
            ids=list(w.b.sh.split('probe'))[:e.SIZE[env]]
            db=load(w.b.w.base.PUBLIC.parent/'train_goals.json')
            goals=[db[i]for i in ids]
        else:
            private=OUT/'sessions.json'
            assert sha(private)==load(OUT/'verified.json')['private']
            db=load(private);assert list(raw)==list(db)
            goals=list(db.values())
        assert [x['instruction_text']for x in goals]==list(raw.values())
        groups=indices([w.b.w.norm(t['query'])for t in goals])
        other={'product_group':indices([t['asin']for t in goals])}
    assert len(groups)==len(raw) and len(set(groups))>1
    return dict(groups=groups,**other),list(map(hx,raw)),hx(raw)
def controls(panel,members):
    x=OUT/('controls_'+panel+'.json')
    y=OUT/('verified_'+panel+'.json')
    first=load(x);second=load(y)
    assert second.pop('receipt')==sha(x)
    assert second.pop('job')!=first.pop('job')and first==second
    assert first['sources']==e.pins('shop',panel) and first['sessions']==hx(list(e.shopkeys(panel).items()))
    assert members==hx(e.shopkeys(panel))
    return dict(hash=sha(y),units=first['controls'])
def collect(tags):
    grid=defaultdict(dict);runs={};panels={};starts={};ids={};pred={};fixed={};labels={};initial={};weights={}
    for t in tasks(tags,'eval1202'):
        job=t['job'];d=OUT/job;info,proof=confirm(OUT,t)
        val=load(d/'validation.json')
        assert val['receipt']==info['receipt']and val['verifier']==t['verifier']
        args=t['args'];assert args==info['args']
        env,panel,m,seed,recipe,mode=u.arguments(args);top=env,panel,m
        key='/'.join([env,panel]);cell=top+(recipe,mode)
        assert proof['seed']==seed and proof['model']==m and t['gpu']=='h100'
        expected=u.pins(env,panel,m,recipe)
        if env=='alf'and m=='qwen3':expected.update(qwen_panel=sha(ROOT/'src/qwen_panel.py'),thinking=False)
        assert info['pins']==expected
        if key not in panels:
            panels[key],ids[key],stamp=subgroup(env,panel)
            panels[key]['members']=stamp
            if env=='shop':fixed[key]=controls(panel,stamp)
        assert info['members']==panels[key]['members']
        if panel!='fixture':
            assert load(REG)['analysis']==sha(Path(__file__))
        state=info['state']
        assert state['before']==initial.setdefault((m,seed),state['before'])
        digest=state['after']
        assert digest==weights.setdefault((env,m,recipe,mode,seed),digest)
        ds=info['training']
        if recipe=='base':assert ds is None and state['before']==digest
        else:
            assert state['before']!=digest
            if 'labels'in ds:
                assert labels.setdefault((env,recipe,seed),ds['labels'])==ds['labels']
        arr=[];audit=val['audit']
        for view in VIEWS:
            rows=w.b.b.readrows(d/(view+'.jsonl.gz'))
            values=r.outcomes(env,rows,ids[key],info['metrics'][view])
            before=hx([row['steps'][0]['before'] for row in rows])
            assert starts.setdefault(key,before)==before
            if env=='alf':
                verify=audit[view]
                assert verify['wins']==int(values[:,0].sum()) and verify['keys']==hx(ids[key])
                assert verify['split']==('train' if panel=='fixture'else'valid_'+panel)
                assert verify['tasks']==len(rows) and verify['actions']==int(values[:,4].sum())
                assert verify['errors']==int(values[:,3].sum())
            arr.append(values)
        if env=='shop':
            summary=audit['rewards']
            assert summary['n']==2*len(ids[key])
            assert summary.get('settled',0)==sum(x[:,3].sum()for x in arr)
            assert summary['actions']==sum(x[:,2].sum()for x in arr)
        y=np.stack(arr,axis=1)
        assert y.shape==(len(ids[key]),2,len(COLUMNS[env]))
        k=int(args[3])
        assert k not in grid[cell] and job not in runs
        grid[cell][k]=y
        counts=y[:,:,0].sum(axis=0).astype(int).tolist()
        print('/'.join(args),counts,flush=True)
        runs[job]=dict(proof,weights=state,validation=sha(d/'validation.json'),outcomes=y.tolist())
    assert runs
    return grid,dict(runs=runs,panels=panels,controls=fixed)
def rules():
    effects={}
    def diff(key,first,second):
        effects[key]=[(1,*first),(-1,*second)]
    for recipe in ('expert','priorA','priorI','help','solo','allHelp','allSolo'):
        for mode in u.MODES:
            diff(recipe+'_'+mode+'_vs_base',(recipe,mode),('base','none'))
        diff(recipe+'_omit',(recipe,'none'),(recipe,'cue'))
        for mode in VIEWS:
            diff(recipe+'_mix_vs_'+mode,(recipe,'mix'),(recipe,mode))
    for mode in u.MODES:
        diff('collection_'+mode,('help',mode),('solo',mode))
        diff('all_collection_'+mode,('allHelp',mode),('allSolo',mode))
        diff('prior_'+mode,('priorI',mode),('priorA',mode))
    for mode in VIEWS:
        diff('gain_help_'+mode,('swapHelp',mode),('help',mode))
        diff('loss_solo_'+mode,('solo',mode),('swapSolo',mode))
        effects['swap_'+mode]=[(c/2,j,k) for n in ('gain_help_','loss_solo_')for c,j,k in effects[n+mode]]
    for alt in ('help','randomHelp','matchedHelp'):
        diff('hide_vs_'+alt,('hideHelp','cue'),(alt,'cue'))
    for key,a,b in [('D','help_omit','solo_omit'),('D_prior','prior_cue','prior_none'),
                    ('D_all','allHelp_omit','allSolo_omit'),('D_swap','swap_cue','swap_none')]:
        effects[key]=effects[a]+[(-z,x,y)for z,x,y in effects[b]]
    return effects
def measure(ci,env,arr):
    result={}
    for i,name in enumerate(COLUMNS[env]):
        a,b=arr[:,:,0,i],arr[:,:,1,i]
        factor=100 if name in ('success','ten','checkout')else 1
        result[name]={k:ci.effect(x,factor)for k,x in
                      [('none',a),('cue',b),('equal',(a+b)/2),('interaction',a-b)]}
    return result
def analyze(grid,panels,controls):
    stats={};intervals={};memo={};comparisons=rules()
    for top in sorted({k[:3]for k in grid}):
        env,panel,m=top
        key='/'.join([env,panel]);meta=panels[key]
        def sample(n):
            if (key,n)not in memo:memo[key,n]=Paired(meta['groups'],n,1202)
            return memo[key,n]
        for cell,fits in sorted(grid.items()):
            if cell[:3]!=top:continue
            name='/'.join(cell)
            seeds=sorted(fits)
            z=np.stack([fits[k]for k in seeds])
            summary=dict(k=seeds,counts=z[:,:,:,0].sum(axis=1).astype(int).tolist(),means=z.mean(axis=(0,1)).tolist())
            if env=='alf':
                f=np.asarray(meta['family'])
                summary['family']={str(j):dict(n=int((f==j).sum()),means=z[:,f==j].mean(axis=(0,1)).tolist())for j in sorted(set(f))}
            else:
                rivals=controls[key]['units']
                for t,control in rivals.items():
                    mat=np.asarray(control['outcomes'])
                    assert mat.shape==(len(meta['groups']),4)
                    summary[t]={COLUMNS[env][i]:{v:sample(len(seeds)).effect(z[:,:,h,i]-mat[:,i],100 if i==0 else 1)
                                for h,v in enumerate(VIEWS)}for i in (0,1)}
            summary['assisted_gain']={c:sample(len(seeds)).effect(z[:,:,1,i]-z[:,:,0,i],100 if c in ('success','ten','checkout')else 1)
                                    for i,c in enumerate(COLUMNS[env])}
            stats[name]=summary
        for name,terms in comparisons.items():
            if any(top+(recipe,mode)not in grid for _,recipe,mode in terms):continue
            ks=sorted(set.intersection(*(set(grid[top+(recipe,mode)])for _,recipe,mode in terms if recipe!='base')))
            if not ks:continue
            score=sum(c*np.stack([grid[top+(recipe,mode)][1 if recipe=='base'else k]for k in ks])for c,recipe,mode in terms)
            est=measure(sample(len(ks)),env,score)
            title='/'.join([*top,name])
            intervals[title]=dict(k=ks,terms=terms,**est)
            if name in ('collection_cue','D','swap_cue','help_omit'):
                print(title,ks,[round(est['success'][v]['mean'],2)for v in (*VIEWS,'interaction')],flush=True)
    return dict(cells=stats,contrasts=intervals)
def test():
    np.random.seed(1202)
    cells={('alf','fixture','o37',j,k):{1:np.zeros((10,2,5))}for j in u.RECIPES for k in u.MODES}
    cells['alf','fixture','o37','help','cue'][1][:4,0,0]=1
    cells['alf','fixture','o37','solo','cue'][1][:7,0,0]=1
    cells['alf','fixture','o37','swapSolo','cue'][1][:4,0,0]=1
    cells['alf','fixture','o37','swapHelp','cue'][1][:7,0,0]=1
    results=analyze(cells,{'alf/fixture':dict(family=['demo']*10,groups=list(range(10)))},{})
    for n,t in [('D',30),('collection_cue',-30),('collection_none',0),('swap_cue',30),('D_swap',30)]:
        stat=results['contrasts']['alf/fixture/o37/'+n]['success']
        assert abs(stat['none']['mean']-t)<1e-7 and stat['cue']['mean']==0
    print('Signs, symmetric exchanges and change of display checked.')
def report(name,tags):
    assert name.isidentifier()
    grid,rec=collect(tags)
    estimates=analyze(grid,rec['panels'],rec['controls'])
    if name=='registered':
        lock=load(REG)
        assert sorted([row['args']for row in rec['runs'].values()])==sorted(lock['arms'])
    sources={str(p.relative_to(ROOT)):sha(p)for p in (Path(__file__),Path(u.__file__),Path(r.__file__),
        ROOT/'src/report1171.py',ROOT/'src/intervals1168.py',ROOT/'src/bxproof.py')}
    freeze(OUT/(name+'.json'),dict(sources=sources,columns=COLUMNS,views=VIEWS,**rec,**estimates))
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':test()
    else:report(sys.argv[1],sys.argv[2:])

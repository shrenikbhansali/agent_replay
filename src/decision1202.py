"""Implement the sealed cross-recipient rule on the complete paired evaluation."""
import os,sys
from pathlib import Path
from collections import Counter
import numpy as np
from bxproof import ROOT,load,freeze,sha
from intervals1168 import Paired
OUT=ROOT/'results/program/1202'
REG=OUT/'declaration.json'
INPUT=OUT/'registered.json'
PRIMARY=('alf/unseen','shop/test')
CHECK='alf/seen'
RECIPIENTS=('o37','qwen3')
VIEWS=('none','cue')
SEEDS=('1','2','3')
def collect(data,lock):
    assert data['views']==list(VIEWS)
    assert lock['analysis']==sha(ROOT/'src/report1202.py')
    assert lock['protocol']==sha(ROOT/lock['design'])
    assert sorted(r['args']for r in data['runs'].values())==sorted(lock['arms'])
    assert len(lock['arms'])==144
    assert set(data['panels'])==set((*PRIMARY,CHECK))
    inputs={};grid={};weights={}
    for r in data['runs'].values():
        env,split,m,k,recipe,mode=r['args']
        assert data['columns'][env][0]=='success'
        name=env+'/'+split
        assert len(data['panels'][name]['groups'])==lock['panels'][env][split]
        if (env,m)not in inputs:
            path=OUT/f'train_{env}_{m}.json'
            assert sha(path)==lock['training'][env+'/'+m]['sha']
            inputs[env,m]=load(path)['data']
        from trace499 import hx
        assert hx(r['inputs'])==inputs[env,m]['/'.join([k,recipe,mode])]['record']
        assert m in RECIPIENTS and k in SEEDS
        assert r['weights']==weights.setdefault((env,m,k,recipe,mode),r['weights'])
        key=(name,m,k,recipe,mode)
        y=np.asarray(r['outcomes'])[:,:,0]
        assert y.shape==(lock['panels'][env][split],2)and np.all((y==0)|(y==1))
        assert key not in grid
        grid[key]=y
    return grid
def ranges(values,groups):
    labels=np.asarray(groups)
    means=[100*values[:,labels!=g].mean()for g in sorted(set(groups))]
    return [float(min(means)),float(max(means))]
def estimate(ci,y,groups):
    assert y.ndim==3 and y.shape[-1]==2
    a,b=y[:,:,0],y[:,:,1]
    def outcome(x):
        return dict(ci.effect(x),omit_one_group=ranges(x,groups))
    return {k:outcome(v)for k,v in [('none',a),('cue',b),('equal',(a+b)/2),('interaction',a-b)]}
def panel(grid,name,groups):
    ci=Paired(groups,len(SEEDS),1202)
    signs={'visible':-1,'D':1}
    effects={};stats={}
    def comparison(m):
        def val(recipe,mode):
            return np.stack([grid[name,m,k,recipe,mode]for k in SEEDS])
        sc,sh=val('solo','cue'),val('solo','none')
        ac,ah=val('help','cue'),val('help','none')
        return dict(visible=ac-sc,hidden=ah-sh,D=(ah-ac)-(sh-sc),as_recorded=ac-sh,
                    omit_help=ah-ac,omit_solo=sh-sc,mixture=val('help','mix')-val('solo','mix'))
    for m in RECIPIENTS:
        effects[m]=comparison(m)
    effects['equal_models']={k:sum(effects[m][k]for m in RECIPIENTS)/len(RECIPIENTS)for k in effects[RECIPIENTS[0]]}
    for m,estimates in effects.items():
        stats[m]={k:estimate(ci,v,groups)for k,v in estimates.items()}
    passes={};directions={}
    for measure,direction in signs.items():
        itv=stats['equal_models'][measure]['none']['interval']
        passes[measure]=bool(min(direction*v for v in itv)>0)
        directions[measure]={m:bool(direction*stats[m][measure]['none']['mean']>0)for m in RECIPIENTS}
    return dict(stats=stats,passes=passes,directions=directions,n=len(groups),groups=len(set(groups)),
                largest_group=max(Counter(groups).values()))
def report():
    lock=load(REG);data=load(INPUT)
    grid=collect(data,lock)
    panels={n:panel(grid,n,p['groups'])for n,p in data['panels'].items()}
    for n,record in panels.items():
        for key,term in [('visible','collection_cue'),('D','D'),('hidden','collection_none')]:
            for m in RECIPIENTS:
                direct=data['contrasts']['/'.join([n,m,term])]['success']
                present=record['stats'][m][key]
                for v in (*VIEWS,'equal','interaction'):
                    for k in direct[v]:assert np.allclose(direct[v][k],present[v][k])
            sign=record['stats']['equal_models'][key]['none']
            print(n,key,round(sign['mean'],2),np.round(sign['interval'],2).tolist())
    decision=dict(conjunction=all(all(panels[n]['passes'].values())for n in PRIMARY),
                  consistent=all(all(q.values())for n in PRIMARY for q in panels[n]['directions'].values()))
    print(decision)
    sources={str(p.relative_to(ROOT)):sha(p)for p in (Path(__file__),REG,INPUT,
             ROOT/lock['design'],ROOT/'src/intervals1168.py',ROOT/'src/trace499.py',ROOT/'src/bxproof.py')}
    freeze(OUT/'decision.json',dict(panels=panels,primary=PRIMARY,secondary=CHECK,decision=decision,sources=sources))
def test():
    index=PRIMARY[0];labels=[i//2 for i in range(24)]
    grid={}
    for m in RECIPIENTS:
        for k in SEEDS:
            for r in ('help','solo'):
                for mode in ('cue','none','mix'):
                    grid[index,m,k,r,mode]=np.zeros((24,2))
            grid[index,m,k,'solo','cue'][:,0]=1
            grid[index,m,k,'help','cue'][:,1]=1
    stats=panel(grid,index,labels)
    assert all(stats['passes'].values())
    assert stats['stats']['equal_models']['D']['interaction']['mean']==200
    assert stats['stats']['equal_models']['visible']['none']['omit_one_group']==[-100.,-100.]
    for seed in SEEDS:grid[index,RECIPIENTS[0],seed,'help','cue'][:,0]=1
    again=panel(grid,index,labels)
    assert all(again['passes'].values())and not again['directions']['visible'][RECIPIENTS[0]]
    print('checked contrasts, shared seeds, group deletion, cross-model sign exception')
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1:] == ['test']:test()
    elif sys.argv[1:] == ['report']:report()
    else:raise ValueError(sys.argv[1:])

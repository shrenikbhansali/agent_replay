"""Typed, paired comparisons of free-text ScienceWorld agents in released environments."""
import sqlite3,sys
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import sciagent1195 as a
from sciagent1195 import ROOT,sha,load,hx,freeze,sw,e,mem,OUT
from bxproof import tasks,confirm
from intervals1168 import Paired
VIEWS=('none','cue')
COLS=e.COLS+('agree_fraction','repeat_fraction','unchanged_fraction')
def scores(row):
    x=e.scores(row);s=dict(zip(e.COLS,x,strict=True))
    return x+[s[k]/max(s['actions']-int(k=='repeats'),1)for k in ('agree','repeats','unchanged')]
def bins(rows):
    agg=defaultdict(Counter)
    for row in rows:
        for i,event in enumerate(row['events']):
            x=agg['first'if i==0 else '2_15'if i<15 else '16_30'if i<30 else '31_100']
            x['steps']+=1;x['agreement']+=event['agree'];x['listed']+=event['listed']
            x['unchanged']+=event['same']
    return dict(agg)
def gather(direct,tags):
    pairs=sw.split()[0]['probe'];units=[t for t,v in pairs]
    assert len(pairs)==len(set(pairs))==165 and len(set(units))==30
    expected=list(map(hx,pairs));initial=[];runs={};grid=defaultdict(dict)
    def load_rows(job,view,stats):
        rows=e.read(OUT/job/(view+'.jsonl.gz'))
        assert [r['key']for r in rows]==expected and [r['task']for r in rows]==units
        assert e.metrics(rows)==stats
        zero=[(r['goal'],r['initial'])for r in rows]
        if not initial:initial.extend(zero)
        assert zero==initial
        return [scores(r)for r in rows],bins(rows)
    node=OUT/direct
    original=load(node/'complete.json');check=load(node/'checked.json')
    assert check.pop('receipt')==sha(node/'complete.json')and check.pop('verifier')!=direct
    assert check==original and original['job']==direct and original['sources']==e.pins()
    assert original['trace']==sha(node/'direct.jsonl.gz')
    control,matches=load_rows(direct,'direct',original['metrics'])
    assert all(r[e.COLS.index('agree')]==r[e.COLS.index('actions')]for r in control)
    runs[direct]=dict(check=sha(node/'checked.json'),score=original['metrics'],outcomes=control,positions=matches)
    training=load(OUT/'memory.json')
    assert training['sources']==mem.pins()and training['bank']==mem.JOB
    starting={};fixed={};device={};masks={}
    for task in tasks(tags,'sciagent1195'):
        job=task['job'];r,trace=confirm(OUT,task);m,seed,arm=task['args']
        assert r['args']==task['args']and trace['seed']==int(seed)and trace['model']==m
        assert r['pins']==a.pins(m)and r['state']['before']==starting.setdefault((m,seed),r['state']['before'])
        assert device.setdefault(m,r['device'])==r['device']
        if arm=='base':assert r['training']is None and r['state']['after']==r['state']['before']
        else:
            meta=r['training'];assert r['state']['after']!=r['state']['before']
            assert meta['stats']['n']==training['totals']['examples']and meta['lessons']==training['lessons']
            for k in ('lessons','labels','order','matches','games'):
                assert fixed.setdefault((seed,k),meta[k])==meta[k]
            assert masks.setdefault((seed,arm),meta['mask'])==meta['mask']
            if arm!='mix':assert meta['shown']==(0 if arm=='never'else meta['stats']['n'])
        z=[load_rows(job,v,r['metrics'][v])for v in VIEWS]
        x=np.stack([v[0]for v in z],axis=1).astype(float)
        assert x.shape==(len(pairs),2,len(COLS))and seed not in grid[m,arm]
        grid[m,arm][seed]=x
        runs[job]=dict(trace,outcomes=x.tolist(),state=r['state'],positions=dict(zip(VIEWS,[v[1]for v in z],strict=True)))
    return units,runs,grid,np.asarray(control,dtype=float)
def macro(units,x):
    assert x.shape[1]==len(units)
    return np.stack([x[:,np.asarray(units)==t].mean(axis=1)for t in sorted(set(units))],axis=1)
def analyze(units,grid,control,seed=1195):
    samplers={};terms={};raw={}
    types=sorted(set(units))
    def means(tag,x,keys):
        mx=macro(units,x)
        raw[tag]=dict(seeds=keys,macro=mx.mean(axis=(0,1)).tolist(),micro=x.mean(axis=(0,1)).tolist(),
             by_seed=mx.mean(axis=1).tolist(),by_task=mx.mean(axis=0).tolist(),wins=x[:,:,:,1].sum(axis=1).tolist())
        print(tag,keys,'macro',mx[:,:,:,0].mean(axis=(0,1)).round(3),'micro',x[:,:,:,0].mean(axis=(0,1)).round(3),
              'wins',raw[tag]['wins'],flush=True)
    means('direct',control[None,:,None,:],['fixed'])
    for (m,arm),group in sorted(grid.items()):
        keys=sorted(group);x=np.stack([group[k]for k in keys])
        means(m+'/'+arm,x,keys)
        for rhs in ('direct','base','always','never'):
            if rhs==arm or arm=='base'and rhs!='direct' or arm=='always'and rhs=='never':continue
            b=grid.get((m,rhs))
            if rhs=='direct':
                paired=keys;yx=np.broadcast_to(control[None,:,None,:],x.shape)
            elif not b:continue
            elif rhs=='base'and len(b)==1:
                paired=keys;yx=np.broadcast_to(next(iter(b.values()))[None],x.shape)
            else:
                paired=sorted(set(keys)&set(b))
                if not paired:continue
                yx=np.stack([b[k]for k in paired])
            xx=np.stack([group[k]for k in paired])
            res=dict(seeds=paired);n=len(paired)
            for view,u,conv in [('macro',types,lambda q:macro(units,q)),('micro',units,lambda q:q)]:
                if (view,n)not in samplers:samplers[view,n]=Paired(u,n,seed)
                ci=samplers[view,n];left,right=conv(xx),conv(yx)
                res[view]={}
                for j,name in enumerate(COLS):
                    scale=100 if name in ('success','failed','limit')or name.endswith('_fraction')else 1
                    res[view][name]=ci.display(left[:,:,0,j],left[:,:,1,j],right[:,:,0,j],right[:,:,1,j],scale)
            tag='/'.join([m,arm+'_vs_'+rhs]);terms[tag]=res
            print(tag,[round(res['macro']['score'][v]['mean'],3)for v in ('none','cue','interaction')],flush=True)
    return dict(types=types,outcomes=raw,contrasts=terms)
def test():
    groups=['x','x','y']
    z=np.zeros((3,2,len(COLS)));x=z.copy();x[0:2,0,0]=60;x[2,0,0]=20;x[:,:,5]=1
    grid={('a','never'):{'1':x,'2':x},('a','always'):{'1':z,'2':z},('a','base'):{'1':z}}
    d=analyze(groups,grid,z[:,0,:])['contrasts']['a/never_vs_always']
    assert d['macro']['score']['interaction']['mean']==40 and abs(d['micro']['score']['none']['mean']-140/3)<1e-8
    print('Unequal type counts and repeated controls passed.')
def report(name,direct,tags):
    units,runs,grid,control=gather(direct,tags)
    files=[Path(__file__),Path(a.__file__),ROOT/'src/bxproof.py',ROOT/'src/intervals1168.py',OUT/'memory.json',mem.PLAN]
    sources={str(p.relative_to(ROOT)):sha(p)for p in files}
    out=dict(units=units,sources=sources,runs=runs,columns=COLS,**analyze(units,grid,control))
    freeze(OUT/(name+'.json'),out)
if __name__=='__main__':
    if sys.argv[1]=='test':test()
    else:report(*sys.argv[1:3],sys.argv[3:])

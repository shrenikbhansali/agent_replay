"""Publish only paired, CPU-replayed 120-game screens. Intervals are conditional on the fitted weights."""
import sqlite3,sys,json,os,collections
import numpy as np
from pathlib import Path
import compare1154 as cp
import student1154 as s
import guard1157 as g
from trace499 import ROOT,sha,hx,put
def cleankeys():
    split=s.h.panels()
    avoid={Path(k).parent.parent for k in split['bank']}
    return {hx(k)for k in split['probe']if Path(k).parent.parent not in avoid}
def collect():
    checked={};rows={}
    order=sorted((s.OUT).glob('*/checked.json'))+sorted((g.OUT).glob('*/checked.json'))+sorted((ROOT/'results/program/1161').glob('*/*/checked.json'))
    for p in order:
        x=cp.load(p);job=p.parent.name
        assert x['job']==job and x['receipt']==sha(p.parent/'complete.json')
        a=cp.load(p.parent/'complete.json')
        assert {k:x[k]for k in a}==a
        assert all(sha(p.parent/f)==z for f,z in a['digests'].items())
        dev=cp.load(p.parent/'environment.json')['device']
        if p.parent.parent==s.OUT:
            m,seed,arm,support,n=x['args'];mode='free'
            lab=(x['training']or{}).get('labels')
            adapter=a['digests'].get('adapter.safetensors')
        else:
            m,parent,mode,support,n=x['args'];arm='base';seed='115401';lab=adapter=None
            if 'variant'in x['pins']:
                support=x['pins']['variant'];assert support==p.parent.parent.name
            if parent!='base':
                if parent not in checked:continue
                source=checked[parent]
                assert source['m']==m and source['device']==dev
                arm=source['arm'];seed=source['seed'];lab=source['labels'];adapter=source['adapter']
                assert adapter==a['source']['adapter']
        if n!='120':continue
        rr=cp.read(p.parent/'trace.jsonl')
        assert s.metrics(rr)==a['metrics']
        failed=[r for r in rr if not r['win']]
        def error(r):return any(not step['legal']for step in r['steps'])
        def loop(r):
            seq=[(z['before'],z['cmd'])for z in r['steps']]
            return len(seq)!=len(set(seq))
        checked[job]=dict(m=m,seed=seed,arm=arm,support=support,mode=mode,device=dev,labels=lab,adapter=adapter,
            metrics=a['metrics'],failure_with_illegal=sum(map(error,failed)),failure_with_repeat=sum(map(loop,failed)),
            first_travel=sum(r['steps'][0]['cmd'].startswith('go to ')for r in rr),
            distinct_first=len(set(r['steps'][0]['cmd']for r in rr)),first_illegal=sum(not r['steps'][0]['legal']for r in rr),any_illegal=sum(map(error,rr)),check=sha(p))
        rows[job]=rr
    return checked,rows
def contrast(rows,a,b,keep=None):
    sel=lambda j:[r for r in rows[j]if keep is None or r['key']in keep]
    l,r=sel(a),sel(b)
    return cp.analyze(l,r)
def interaction(rows,ids,keep):
    ll,lv,vl,vv=([r for r in rows[j]if r['key']in keep] for j in ids)
    assert [x['key']for x in ll]==[x['key']for x in lv]==[x['key']for x in vl]==[x['key']for x in vv]
    grouped=collections.defaultdict(list)
    for a,b,c,d in zip(ll,lv,vl,vv,strict=True):
        grouped[a['room']].append(cp.win(d)-cp.win(b)-cp.win(c)+cp.win(a))
    agg=np.array([[sum(v),len(v)]for v in grouped.values()])
    rng=np.random.default_rng(1160);mult=rng.multinomial(len(agg),[1/len(agg)]*len(agg),size=10000)
    vals=(mult*agg[:,0]).sum(axis=1)/(mult*agg[:,1]).sum(axis=1)
    return [round(float(t)*100,3)for t in [agg[:,0].sum()/agg[:,1].sum(),*np.percentile(vals,[2.5,97.5])]]
def summarize():
    runs,rows=collect();clean=cleankeys()
    lookup={}
    for j,x in runs.items():
        key=(x['m'],x['seed'],x['mode'],x['arm'],x['support'])
        assert key not in lookup,key
        lookup[key]=j
        x['clean_wins']=sum(r['win']for r in rows[j]if r['key']in clean)
    contrasts=[];interactions=[]
    for m,seed,mode in sorted({key[:3]for key in lookup}):
        find=lambda arm,support:lookup.get((m,seed,mode,arm,support))
        for view in ('none','cue'):
            for src,target in [('hash','memory'),('human','memory'),('visible','memory'),('memory','mix'),('visible','mix'),('mix','show'),('mix','hide'),('hide','show'),('mix','latehide'),('mix','lateshow'),('latehide','lateshow'),('mixblank','showblank'),('mixblank','hideblank'),('showblank','hideblank'),('hideblank','hide'),('showblank','show'),('mixblank','mix')]:
                a=find(src,view);b=find(target,view)
                if not a or not b:continue
                assert runs[a]['device']==runs[b]['device']
                if src not in ('hash','human'):assert runs[a]['labels']==runs[b]['labels']
                contrasts.append(dict(m=m,seed=seed,mode=mode,view=view,source=src,target=target,ids=[a,b],
                    all=contrast(rows,a,b),sensitivity=contrast(rows,a,b,clean)))
        for src,target in [('none','empty'),('none','hash'),('hash','cue'),('empty','cue'),('none','cue')]:
            a=find('visible',src);b=find('visible',target)
            if not a or not b:continue
            assert runs[a]['adapter']==runs[b]['adapter'] and runs[a]['device']==runs[b]['device']
            contrasts.append(dict(m=m,seed=seed,mode=mode,view='swap',source=src,target=target,ids=[a,b],
                all=contrast(rows,a,b),sensitivity=contrast(rows,a,b,clean)))
        ids=[find(a,v) for a in ('memory','visible') for v in ('none','cue')]
        if all(ids):
            assert len({runs[j]['labels']for j in ids})==1
            assert all(runs[ids[i]]['adapter']==runs[ids[i+1]]['adapter']for i in (0,2))
            interactions.append(dict(m=m,seed=seed,mode=mode,ids=ids,
                all=interaction(rows,ids,{r['key']for r in rows[ids[0]]}),sensitivity=interaction(rows,ids,clean)))
    return dict(analysis=sha(Path(__file__)),paired=sha(Path(cp.__file__)),clean_n=len(clean),
        runs=runs,contrasts=contrasts,interactions=interactions)
if __name__=='__main__':
    report=summarize()
    if len(sys.argv)>1:
        assert sys.argv[1].isalnum()
        put(ROOT/'results/program/1160'/(sys.argv[1]+'.json'),report)
    print('clean n',report['clean_n'])
    for j,x in report['runs'].items():
        print(j,x['m'],x['arm'],x['mode'],x['support'],x['metrics']['wins']['50'],x['clean_wins'],x['failure_with_illegal'],x['failure_with_repeat'])
    for x in report['contrasts']:print(x['m'],x['seed'],x['mode'],x['view'],x['target'],'minus',x['source'],x['all']['pp'],x['sensitivity']['pp'])
    for x in report['interactions']:print('interaction',x)

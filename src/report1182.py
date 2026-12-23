"""Separate the gains from ranking, progress, and the suggestion interface."""
import sqlite3,sys
from pathlib import Path
import numpy as np
import navigation1182 as b
from report1175 import COLUMNS,scores
from intervals1168 import Paired
from bxproof import ROOT,read,load,sha,freeze,confirm,tasks
import gzip,json
MEASURES={**COLUMNS,'arrivals':1,'recommendations':1,'actionable':1,'follows':1,'novel':1,'first_follow':100}
PAIRS=[('memory','none'),('empty','none'),('repeat','empty'),('clock','repeat'),('count','clock'),
       ('unvisited','repeat'),('unvisited','clock'),('unvisited','count'),('unvisited','none'),
       ('memory','unvisited'),('global','unvisited'),('memory','global'),('memory','clock')]
def condense(row):
    steps=row['steps']
    return scores(row)+[sum(x['arrived']for x in steps),sum(x['offered']for x in steps),
            sum(x['actionable']for x in steps),sum(x['actionable']and x['agrees']for x in steps),
            sum(x['new']for x in steps),int(steps[0]['agrees'])]
def analyze(tags):
    runs={};refs={};starts=None;grid={};models={};parent={}
    for task in tasks(tags,'navigation1182'):
        info,rec=confirm(b.OUT,task);m,arm,part=task['args']
        j=task['job']
        assert info['args']==task['args']and m==rec['model']and rec['seed']==115401
        assert rec['device']==models.setdefault(m,rec['device'])
        pair=(m,arm)
        assert info['adapter']==parent.setdefault(pair,info['adapter'])
        assert info['source']==refs.setdefault(pair,b.reference(m,arm))
        data={};extra={}
        for mode,metrics in info['metrics'].items():
            with gzip.open(b.OUT/j/(mode+'.jsonl.gz'),'rt')as f:rr=[json.loads(x)for x in f]
            assert b.metrics(rr)==metrics and len(rr)==120
            positions=[(r['key'],r['room'],r['family'],r['steps'][0]['before'])for r in rr]
            if starts is None:starts=positions
            assert starts==positions and len(set(x[0]for x in starts))==120
            if mode=='none':
                old=read(b.s.OUT/refs[pair]['job']/'trace.jsonl')
                assert [r['key']for r in rr]==[r['key']for r in old]
                extra['rerun']=dict(
                    different_commands=sum([x['cmd']for x in r['steps']]!=[x['cmd']for x in z['steps']]for r,z in zip(rr,old,strict=True)),
                    different_wins=sum(r['win']!=z['win']for r,z in zip(rr,old,strict=True)))
            data[mode]=[condense(r)for r in rr]
            assert (m,arm,mode)not in grid
            grid[m,arm,mode]=np.asarray(data[mode])
        runs[j]={**rec,**extra,'source':refs[pair],'adapter':parent[pair],'outcomes':data}
        print(j,m,arm,{k:v['wins']['50']for k,v in info['metrics'].items()},extra,flush=True)
    assert runs
    rooms=[z[1]for z in starts];ci=Paired(rooms,1,1182)
    units=[[z[2],sorted(set(rooms)).index(z[1])]for z in starts]
    contrasts={}
    for m in sorted(models):
        for a,v in PAIRS:
            for arm in ('visible','memory','mix'):
                x=grid.get((m,arm,a));y=grid.get((m,arm,v))
                if x is None or y is None:continue
                name='/'.join([m,arm,a,v])
                rec=contrasts[name]={}
                for col,(metric,scale)in enumerate(MEASURES.items()):
                    rec[metric]=ci.change(x[:,col],y[:,col],scale)
                if arm=='visible':continue
                z=grid.get((m,'visible',a));w=grid.get((m,'visible',v))
                if z is None or w is None:continue
                contrasts['/'.join([m,'visible_minus_'+arm,a,v])]={
                    metric:ci.effect((z[:,j]-w[:,j])-(x[:,j]-y[:,j]),scale)
                    for j,(metric,scale)in enumerate(MEASURES.items())}
    sources={f.name:sha(f)for f in (Path(__file__),b.PLAN,Path(b.__file__),ROOT/'src/report1175.py',
                                    ROOT/'src/intervals1168.py',ROOT/'src/bxproof.py')}
    return dict(sources=sources,columns=list(MEASURES),units=units,rooms=ci.groups,comparisons=contrasts,runs=runs)
if __name__=='__main__':
    name,*tags=sys.argv[1:]
    freeze(b.OUT/(name+'.json'),analyze(tags))

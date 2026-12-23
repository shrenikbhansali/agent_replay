"""Factorial analysis of the successor experiments. Every cell needs two matching receipts."""
import sqlite3,sys,collections
from pathlib import Path
import numpy as np
import successor1168 as u
from intervals1168 import Paired
from bxproof import tasks,confirm,load,read,sha,freeze,ROOT

def collect(tags):
    units={};runs={};grid={};init={};labels={};order={};devices={}
    for t in tasks(tags,'successor1168'):
        job=t['job'];node=u.OUT/job
        rec,out=confirm(u.OUT,t);args=rec['args']
        assert args==t['args']
        m,seed,start,donor,view,log,subset,practice,rate=args
        assert m==out['model']and out['seed']==int(seed)
        assert rec['device']==devices.setdefault(m,rec['device'])
        assert rec['state']['before']==init.setdefault((m,start,seed),rec['state']['before'])
        if start!='fresh':
            _,pr=u.parent_info(m,start);assert rec['pins']['parent']==pr
        if log!='skip':
            ds=rec['training'];q=(donor,view,log,subset,seed)
            assert ds['labels']==labels.setdefault(q,ds['labels'])
            assert ds['stats']['steps']==ds['games'] and ds['stats']['n']==8*ds['games']
            level=(donor,view,seed,('all',log)if subset=='all'else'common')
            assert ds['order']==order.setdefault(level,ds['order'])
        assert set(rec['metrics'])==({'none','cue'}if start=='fresh'else {'none','cue','retention'})
        cells={}
        for mode,metrics in rec['metrics'].items():
            key='old'if mode=='retention'else'new'
            rr=read(node/(mode+'.jsonl'))
            assert u.s.metrics(rr)==metrics and len(rr)==(120 if key=='old'else 212)
            idx=[(v['key'],v['family'],v['room'])for v in rr]
            assert len(set(idx))==len(idx)and idx==units.setdefault(key,idx)
            cells[mode]=[[int(v['win']),int(v['win']and len(v['steps'])<=10),
                          len(v['steps'])if v['win']else 50,sum(not x['legal']for x in v['steps'])]for v in rr]
        k=(m,donor,view,subset,rate,start,log,practice)
        assert seed not in grid.setdefault(k,{})
        grid[k][seed]={key:np.asarray(v)for key,v in cells.items()}
        runs[job]={**out,'state':rec['state'],'outcomes':cells}
    return units,runs,grid

def estimate(tags):
    units,runs,grid=collect(tags)
    groups={k:[row[2]for row in idx] for k,idx in units.items()}
    locations={k:sorted(set(v))for k,v in groups.items()}
    samples={}
    def paired(which,n):
        key=(which,n)
        if key not in samples:samples[key]=Paired(groups[which],n,1168)
        return samples[key]
    effects={}
    for top in sorted({k[:5]for k in grid}):
        m,donor,view,subset,rate=top
        def estimate_one(name,terms):
            cc=[(v,top+key)for v,key in terms]
            if any(k not in grid for _,k in cc):return
            seeds=sorted(set.intersection(*(set(grid[k])for _,k in cc)))
            if not seeds:return
            def val(key,support,col):
                return np.stack([grid[key][s][support][:,col]for s in seeds])
            pair=len(cc)==2 and cc[0][0]==1 and cc[1][0]==-1
            on_old=all('retention'in grid[k][seeds[0]]for _,k in cc)
            row=dict(seeds=seeds,terms=terms)
            for col,metric in enumerate(('wins','fast','cost','illegal')):
                scale=100 if col<2 else 1
                ci=paired('new',len(seeds))
                if pair:
                    aa,bb=(key for _,key in cc)
                    z=ci.display(val(aa,'none',col),val(aa,'cue',col),val(bb,'none',col),val(bb,'cue',col),scale)
                else:
                    d0,d1=[sum(v*val(k,sup,col)for v,k in cc)for sup in ('none','cue')]
                    z={label:ci.effect(d,scale)for label,d in zip(('none','cue','interaction','equal'),
                       (d0,d1,d0-d1,(d0+d1)/2),strict=True)}
                if on_old:
                    old=paired('old',len(seeds))
                    z['retention']=old.effect(sum(v*val(k,'retention',col)for v,k in cc),scale)
                row[metric]=z
            prefix=':'.join(top)
            effects.setdefault(prefix,{})[name]=row
        def diff(name,A,B):estimate_one(name,[(1,A),(-1,B)])
        for start in ('fresh','I','A'):
            for practice in ('none','cue'):
                diff('log_'+start+'_'+practice,(start,'I',practice),(start,'A',practice))
            for log in ('I','A'):
                diff('practice_'+start+'_'+log,(start,log,'none'),(start,log,'cue'))
                if start!='fresh':
                    for v in ('none','cue'):
                        diff('update_'+start+'_'+log+'_'+v,(start,log,v),(start,'skip','none'))
        diff('parents',('I','skip','none'),('A','skip','none'))
        diff('self',('I','I','none'),('A','A','none'))
        for practice in ('none','cue'):
            for log in ('I','A'):
                diff('parent_'+log+'_'+practice,('I',log,practice),('A',log,practice))
            for attr,weights in [('log',[.5,-.5,.5,-.5]),('parent',[.5,.5,-.5,-.5]),('parent_by_log',[1,-1,-1,1])]:
                estimate_one('average_'+attr+'_'+practice,[(v,(i,j,practice))for v,(i,j)in
                             zip(weights,[('I','I'),('I','A'),('A','I'),('A','A')],strict=True)])
        for start in ('fresh','I','A'):
            estimate_one('average_practice_'+start,[(v,(start,log,sup))for v,log,sup in
                         [(.5,'I','none'),(-.5,'I','cue'),(.5,'A','none'),(-.5,'A','cue')]])
    public={k:[[f,locations[k].index(room)]for _,f,room in panel]for k,panel in units.items()}
    return dict(sources={f.name:sha(f)for f in (Path(__file__),ROOT/'src/bxproof.py',ROOT/'src/intervals1168.py',u.PLAN)},
                units=public,groups={k:len(v)for k,v in locations.items()},runs=runs,contrasts=effects)
def short(row):
    return [round(row['mean'],2)]+[round(v,2)for v in row['interval']]
if __name__=='__main__':
    name,*tags=sys.argv[1:]
    data=estimate(tags)
    assert data['contrasts']
    for k,body in data['contrasts'].items():
        for a,z in body.items():
            if a in ('log_fresh_none','average_practice_fresh','average_log_none','average_parent_none','parents'):
                print(k,a,z['seeds'],*[short(z['wins'][v])for v in ('none','cue')],flush=True)
    freeze(u.OUT/(name+'.json'),data)

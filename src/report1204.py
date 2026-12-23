"""Verify the coverage and unique-position comparisons and reuse the 1198 contrasts."""
import os,sqlite3,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from bxproof import ROOT,confirm,tasks,freeze,load,sha
import practice1204 as p
import report1198 as r
from practice1204 import OUT,PLAN,a,b,g,VIEWS
def collect(tags):
    runs={};pairs=defaultdict(dict);panels={};labels={};order={};start={};weights={};tips={}
    for t in tasks(tags,'practice1204'):
        job=t['job'];d=OUT/job
        x,rec=confirm(OUT,t)
        env,m,seed,donor,arm,v,q,mode=p.check_args(t['args'])
        assert t['args']==x['args']and t['gpu']=='h100'and rec['model']==m and rec['seed']==seed
        lock=p.pins(env,m,donor)
        if env=='alf'and m=='qwen3':lock.update(qwen_panel=sha(ROOT/'src/qwen_panel.py'),thinking=False)
        assert x['pins']==lock
        group=env,m,str(seed),donor,arm,q
        ds=x['training'];audit=ds['audit']
        source,rows,slots,proof=p.pick(env,donor,arm,v,q)
        assert ds['collector']==source and proof==audit and ds['stats']['n']==audit['lessons']
        assert ds['stats']['steps']==(ds['stats']['n']+7)//8
        if q=='unique':
            assert not audit['repeated']and audit['max_size']<=(8 if env=='alf'else 10)
            same=[audit[k]for k in ('sizes','keys','lessons')]+[ds['order']]
            assert same==order.setdefault(group,same)
        y=[ds['labels'],ds['order'],ds['stats']['out'],ds.get('clipped',0),audit]
        assert y==labels.setdefault(group+(v,),y)
        assert x['state']['before']==weights.setdefault((m,seed),x['state']['before'])
        if env not in panels:panels[env]=r.units(env)
        units=panels[env][0]
        values=[]
        for view in VIEWS:
            series=r.read(d/(view+'.jsonl'))if env=='alf'else b.b.readrows(d/(view+'.jsonl.gz'))
            before=p.hx([z['steps'][0]['before']for z in series])
            assert before==start.setdefault(env,before)
            values.append(r.outcomes(env,series,units,x['metrics'][view]))
        arr=np.stack(values,axis=1)
        runs[job]=dict(rec,weights=x['state'],budget=x['budget'],outcomes=arr.tolist())
        slot=pairs[env,m,donor,arm,q,v,mode];assert str(seed)not in slot
        slot[str(seed)]=arr
        tips[job]=dict(schedule=q,history=v,replay=mode,steps=ds['stats']['steps'],lessons=audit['lessons'],
                     repeated=audit['repeated'],games=ds['games'],subset=audit['keys'],input=ds['stats']['inp'],
                     output=ds['stats']['out'],shortened=ds.get('clipped'),shown=ds['shown'])
    assert runs
    return runs,panels,pairs,tips
def main(name,tags):
    runs,panels,grid,tips=collect(tags)
    cells,terms=r.analyze(grid,panels)
    assert terms
    sources={str(pth.relative_to(ROOT)):sha(pth)for pth in [PLAN,Path(__file__),Path(p.__file__),Path(r.__file__),
              ROOT/'src/report1171.py',ROOT/'src/intervals1168.py',ROOT/'src/bxproof.py']}
    freeze(OUT/(name+'.json'),dict(runs=runs,sources=sources,job=os.environ['SLURM_JOB_ID'],columns=r.COLUMNS,
                 units={k:groups for k,(_,groups)in panels.items()},cost=tips,outcomes=cells,contrasts=terms))
if __name__=='__main__':
    os.umask(0o077);main(sys.argv[1],sys.argv[2:])

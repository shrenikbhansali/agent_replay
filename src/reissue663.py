"""Project the public behavior orders onto ALFWorld. Curator and release checks."""
import sqlite3,os,sys,collections,itertools
import project662 as orders
import split647 as split
from split647 import ROOT,Path,hx,sha,put,load,lib,audit,lang,wording,lessons
OUT=ROOT/'results/program/663'
LOCK=OUT/'verified.json'
DOC=ROOT/'notes/663_pre.md'
def pins():
    return {str(p.resolve().relative_to(ROOT)):sha(p)for p in
      (DOC,Path(__file__),Path(orders.__file__),Path(split.__file__),orders.LOCK,split.LOCK,lessons.LOCK,Path(lib.__file__),Path(lessons.__file__))}
def run():
    stamp=pins();proof=load(orders.LOCK)
    assert orders.pins()==proof['pins']
    groups,desc=audit.enrolled()
    train=groups['warm']+groups['acquire']
    names={hx(k):k for k in train}
    assert len(names)==696
    raw={}
    for pool in ('initial','demo'):
        rows,ref=audit.actions(pool)
        assert not ref
        for x in rows:
            key=x['case'];raw[key]=split.packed(x,desc[key])
    assert set(names)==set(raw)
    maps={};schedule={};stages=[]
    for seed in ('1','2','3'):
        p=orders.OUT/f'order{seed}.json'
        assert sha(p)==proof['files'][seed]
        classes=proof['summary'][seed]['order']
        line=[]
        for task,block in zip(classes,load(p),strict=True):
            first=list(dict.fromkeys(k for k,j in block))
            assert len(first)==116 and {desc[q]['family']for q in first}=={task}
            assert all([k,j] in block for k in first for j in range(3))
            if task not in maps:
                maps[task]=len(maps);stages.append(first)
            ident=maps[task]
            assert stages[ident]==first;line.append(ident)
        assert len(set(line))==6
        schedule[seed]=line
    assert set(sum(stages,[]))==set(names)and len(stages)==6
    export={};summary=[];keys={}
    for idx,stage in enumerate(stages):
        cases=stage[:32];further=stage[32:]
        demo=[];public=[]
        for q in cases:
            g=raw[q];d=desc[q]
            assert g['q']==lessons.human(d)
            variants=d['annotations'][:2]
            steps=g['steps']
            if steps:
                steps[0]['obs']=wording.amended(steps[0]['obs'],g['q'],variants[0])
            demo.append(dict(case=q,q=variants[0],second=variants[1],approved=g['approved'],steps=steps))
        for group,subset,j in (('repeat',cases,2),('new',further,0)):
            for q in subset:
                g=raw[q];d=desc[q]
                if not g['steps']:raise ValueError(('no opening',q))
                z=g['steps'][0]
                prev=d['annotations'][0]if group=='repeat'else g['q']
                goal=d['annotations'][j]
                obs=wording.amended(z['obs'],prev,goal)
                public.append(dict(case=q,q=goal,obs=obs,menu=z['menu']))
                keys[q]=names[q]
        bank=lib.learn(demo);valid=[g for g in demo if lib.bind(g,bank)]
        assert len(bank)==1 and len(valid)>=3
        known={lessons.norm(g[x])for g in valid for x in ('q','second')}
        summary.append(dict(type=idx,accepted=sum(g['approved']for g in demo),eligible=len(valid),
            support=next(iter(bank.values()))['n'],repeatmatch=sum(lessons.norm(x['q'])in known for x in public[:32]),
            newmatch=sum(lessons.norm(x['q'])in known for x in public[32:]),distinct=len(known)))
        export[f'train{idx}']=demo
        export[f'public{idx}']=public
    assert len(keys)==696 and stamp==pins()
    export.update(keys=keys,helper=dict(maps=maps,summary=summary))
    files={k:put(OUT/(k+'.json'),v)for k,v in export.items()}
    print('streams',schedule,'summaries',summary,flush=True)
    print('verified',put(LOCK,dict(files=files,pins=stamp,schedule=schedule,job=os.environ['SLURM_JOB_ID'])))
def release(what):
    p=OUT/(what+'.json')
    assert sha(p)==load(LOCK)['files'][what]
    return load(p)
def get(seed,i,kind='train'):
    assert str(seed)in ('1','2','3') and 0<=i<6 and kind in ('train','public')
    return release(kind+str(load(LOCK)['schedule'][str(seed)][i]))
if __name__=='__main__':
    os.umask(0o077);run()

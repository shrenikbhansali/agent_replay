"""Paired estimates from checked teacher or student runs. No GPU, no evaluation split."""
import sqlite3,sys,json,collections
from pathlib import Path
import numpy as np
import student1154 as s
def load(p):
    return json.loads(p.read_text())
def read(p):
    return [json.loads(x) for x in p.read_text().splitlines()]
def win(g,t=50):return int(g['win'] and len(g['steps'])<=t)
def cost(g):return len(g['steps']) if g['win'] else 50
def analyze(l,r,seed=1154):
    ident=lambda g:(g['key'],g['room'],g['family'])
    assert list(map(ident,l))==list(map(ident,r))
    loc=sorted({g['room']for g in l})
    pairs=list(zip(l,r,strict=True))
    rng=np.random.default_rng(seed)
    mult=rng.multinomial(len(loc),np.ones(len(loc))/len(loc),size=10000)
    sizes=np.array([sum(x['room']==i for x in l) for i in loc])
    den=(mult*sizes).sum(axis=1)
    def measure(f,scale):
        ds=np.array([sum(f(y)-f(x) for x,y in pairs if x['room']==i)for i in loc])
        delta=scale*ds.sum()/len(l)
        bound=np.percentile(scale*(mult*ds).sum(axis=1)/den,[2.5,97.5])
        return [round(float(x),3)for x in (delta,*bound)]
    return dict(n=len(l),rooms=len(loc),wins=[sum(map(win,z))for z in (l,r)],
        gains=sum(y['win']and not x['win']for x,y in pairs),losses=sum(x['win']and not y['win']for x,y in pairs),
        pp=measure(win,100),within10=measure(lambda x:win(x,10),100),cost=measure(cost,1),
        by_family={t:[sum(win(x)for x in z if x['family']==t)for z in(l,r)]for t in sorted({x['family']for x in l})})
def teachers():
    proof=load(s.LOCK)
    assert proof['pins']==s.a.pins()
    runs={m:s.a.read(m,j)for m,j in proof['jobs'].items()}
    assert all(s.sha(s.a.OUT/m/j/'trace.jsonl')==proof['traces'][m] for m,j in proof['jobs'].items())
    common=proof['common']
    both=sum(g['win'] and h['win'] for g,h in zip(runs['hash'],runs['memory']))
    commonrows={m:[v[i]for i in common]for m,v in runs.items()}
    p=s.h.panels()
    scenario=lambda group:{Path(k).parent.parent.name for k in group}
    repeated=len(scenario(p['bank'])&scenario(p['probe']))
    overlap=len(scenario(p['probe'])&scenario(s.a.sample()))
    assert overlap==0
    return dict(common=len(common),hash_memory_both=both,bank_probe_scenarios=repeated,train_probe_scenarios=overlap,
        contrasts={m:analyze(runs['hash'],runs[m])for m in ['memory','human']},
        practice={m:dict(steps=sum(len(g['steps'])for g in rows),off_menu=sum(t['cmd']not in t['menu']for g in rows for t in g['steps']),
           search=sum(t['search']for g in rows for t in g['steps']),first_pickup=sum(next((i for i,t in enumerate(g['steps']) if t['cmd'].startswith('take ')),0)for g in rows))
           for m,rows in commonrows.items()})
def student(job):
    path=s.OUT/job
    x=load(path/'checked.json')
    assert x['job']==job and x['receipt']==s.sha(path/'complete.json')
    assert all(s.sha(path/k)==v for k,v in x['digests'].items())
    rows=read(path/'trace.jsonl')
    assert s.metrics(rows)==x['metrics']
    return x,rows,load(path/'environment.json')['device']
def compare(i,j):
    x,l,u=student(i);y,r,v=student(j)
    assert u==v and x['args'][:2]==y['args'][:2]
    if {x['args'][2],y['args'][2]}=={'memory','visible'}:
        assert x['training']['labels']==y['training']['labels']
    return dict(ids=[i,j],device=u,arms=[x['args'],y['args']],**analyze(l,r))
if __name__=='__main__':
    print(json.dumps(teachers()if len(sys.argv)==1 else compare(*sys.argv[1:]),indent=1))

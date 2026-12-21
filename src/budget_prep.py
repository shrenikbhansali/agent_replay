"""296. Prepare issued states using training scores, without any new request labels."""
import sys,time,argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from joint_agent import Meta,Spec,MODES
from score_cert import replay,moments,squash
from live_data import write,read,sha,OUT,ROOT,label
from graph_public import AREACODES,paths,load
from api_bank import completed
TOOL=OUT/'budget';TOOL.mkdir(exist_ok=True)
RULES={'small':Spec(charge=.2,premium=.5),'medium':Spec(charge=.01),
       'wide':Spec(gate='fixed',floor=.25,charge=.05,premium=.5)}
def setup(m,a,rule):return SimpleNamespace(model='olmo'+str(m),area=a,practice=rule,serve='both',tag='a',seed=286)
def folder(m,a,rule):return TOOL/('state_'+label(setup(m,a,rule)))
def modules():
    return [ROOT/'src'/f'{s}.py'for s in ('budget_prep','joint_agent','joint_fit','score_cert','mask_agent','teaching',
        'plan_cert','rule_program','compiled_rules','agent_signals','live_policy','graph_engine','graph_public','archive_fit')]
def checkpoint(m,a,rule):
    name=label(setup(m,a,rule))
    d=completed(name);path=d/'adapter3'/'adapter_model.safetensors'
    assert sha(d/'stage3.json')==read(d/'done.json')['stages'][3]
    assert sha(path)==read(d/'stage3.json')['adapter']
    return path
def prep(m,a,rule):
    tick=time.monotonic()
    q=setup(m,a,rule)
    v=replay(q)
    dest=folder(m,a,rule)
    dest.mkdir(exist_ok=True)
    assert not (dest/'meta.json').exists()
    data={u:v.vals[u]for u in v.plans}
    assert set(data).isdisjoint(v.dev)
    cal=moments(v.bs,v.plans,data)
    obs={u:squash(x,cal,1.)for u,x in data.items()}
    agent=Meta(v.bs,v.book,v.plans)
    records={}
    for key,spec in RULES.items():
        t0=time.monotonic()
        fit=agent.train(obs,spec);state=agent.issue(fit)
        ck=state.export(dest,key)
        t1=time.monotonic()
        u,b=state.emit(v.bs,v.book,v.dev)
        t2=time.monotonic()
        p=dest/f'{key}.npz'
        np.savez_compressed(p,**{name:np.concatenate([v0.flatten()for v0 in vals.values()])for name,vals in [('cheap',u),('bound',b)]})
        records[key]=dict(state=ck,tensors=sha(p),fit=t1-t0,evaluate=t2-t1)
        print('prepared',label(q),key,[round(f.stats['bavg'],5)for f in fit.values()],t1-t0,t2-t1,flush=True)
    path=checkpoint(m,a,rule)
    report=dict(ledger=str(v.path.name),adapter=sha(path),model=m,area=a,practice=rule,items=list(v.dev),cal=cal,variants=records,
         files={f.name:sha(f)for f in modules()+paths(AREACODES[a])},time=time.monotonic()-tick)
    digest=write(dest/'meta.json',report)
    print('bank',label(q),digest,round(report['time'],1),flush=True)
def bundle(m,a,rule,dev):
    dest=folder(m,a,rule)
    info=read(dest/'meta.json')
    assert list(dev)==info['items']
    assert info['files']=={f.name:sha(f)for f in modules()+paths(AREACODES[a])}
    assert info['adapter']==sha(checkpoint(m,a,rule))
    table={}
    for key,data in info['variants'].items():
        p=dest/f'{key}.npz';assert sha(p)==data['tensors']
        def extract(vals):
            y={};i=0
            for u,b in dev.items():
                j=i+b.ids.size
                y[u]=vals[i:j].reshape(b.ids.shape)
                i=j
            assert len(vals)==i and np.isfinite(vals).all()
            return y
        with np.load(p)as z:
            assert z['bound'].min()>0
            table[key]=extract(z['cheap']),extract(z['bound'])
    return info,table
if __name__=='__main__':
    for s in sys.argv[1]:
        for a in sys.argv[2]:prep(s,a,sys.argv[3])


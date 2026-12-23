"""Change collection help at fixed collector weights and compare later learners."""
import sqlite3,sys,os
from pathlib import Path
import collect1198 as g
from collect1198 import ROOT,OUT,INDEX,VIEWS,DONORS,SHOPS,load,sha,freeze,a,b
import repro1197 as r97
from successor1168 import adapter_digest
import cxlearn938 as l
def pins(env,m,donor):
    core=a.pins(m)if env=='alf'else b.pins(m,SHOPS[donor])
    return {**core,**g.sources(),**{str(f.relative_to(ROOT)):sha(f)for f in (Path(__file__),INDEX,Path(r97.__file__))}}
def verify_args(args):
    env,m,seed,donor,arm,v,group,mode=args;seed=int(seed)
    assert env in DONORS and donor in DONORS[env]and m in ('o37','qwen3','phi14')
    assert arm in ('A','I')and v in VIEWS and group in ('common','all')and mode in (*VIEWS,'mix')
    assert 0<=seed-{'alf':116801,'shop':119101}[env]<=2
    assert load(INDEX)['sources']==g.sources()
    return env,m,seed,donor,arm,v,group,mode
def fit_data(tk,args):
    env,m,seed,donor,arm,v,group,mode=verify_args(args)
    return g.training(tk,env,seed,donor,arm,group,v,mode)
def configure(env,m):
    if env=='alf':a.c.configure(m)
    else:b.configure(m)
def preflight(m,donor='o37'):
    for env in ('alf','shop'):
        configure(env,m);tk=l.c.get_tokenizer(m)
        for arm in ('A','I'):
            order=None
            for v in VIEWS:
                labels=None
                for mode in VIEWS:
                    args=[env,m,116801 if env=='alf'else 119101,donor,arm,v,'common',mode]
                    xs,ds=fit_data(tk,args)
                    if labels is None:labels=ds['labels']
                    if order is None:order=ds['order']
                    assert labels==ds['labels']and order==ds['order']
                    print(env,m,arm,v,mode,ds['games'],ds['stats'],ds['shown'],flush=True)
def score(env,path,tk,r,state):
    metrics={};files=[]
    if env=='alf':
        games,_=a.u.panels()
        for view in VIEWS:
            metrics[view]=a.u.deploy(path,view,games,view,r,tk)
            if r is not None:assert state==adapter_digest(r)
            files.append(view+'.jsonl')
    else:
        goals=b.target()
        with b.w.shop()as client:
            for view in VIEWS:
                metrics[view]=b.b.evaluate(path,client,goals,view,r,tk)
                if r is not None:assert state==adapter_digest(r)
                files.append(view+'.jsonl.gz')
        assert client.summary['n']==2*len(goals)
        assert client.summary.get('settled',0)==sum(x['checkout']for x in metrics.values())
        assert client.summary['actions']==sum(x['actions']for x in metrics.values())
    return metrics,files
def init(path,m,seed,budget,check):
    if check:
        prev=load(path/'complete.json')
        assert all(sha(path/f)==h for f,h in prev['digests'].items())
        return None,l.c.get_tokenizer(m),prev['state']
    path.mkdir(parents=True)
    r=l.init(m,seed,path);r.budget=budget
    return r,r.tok,dict(before=adapter_digest(r))
def learn(r,path,xs,state):
    if r is None:bill=load(path/'bill.json')
    else:
        bill=l.train(r,xs)
        a.put(path/'bill.json',bill)
        state['after']=adapter_digest(r)
    l.checkbill(bill,xs)
    assert state['before']!=state['after']and bill['lr']==.0001
def run(args,job,check):
    env,m,seed,donor,arm,v,group,mode=verify_args(args)
    if not check:r97.setup('strict')
    configure(env,m)
    node=OUT/job;lock=pins(env,m,donor)
    budget=({'phi14':2304}.get(m,5120)if env=='alf'else {'qwen3':4096,'phi14':2688}.get(m,5120))
    r,tk,state=init(node,m,seed,budget,check)
    meta=load(node/'environment.json')
    assert meta['seed']==seed and meta['model']==m and meta['base']==load(ROOT/'env'/(m+'.json'))
    xs,ds=fit_data(tk,args)
    if check:
        prev=load(node/'complete.json')
        assert prev['training']==ds and prev['args']==args and prev['pins']==lock
    else:print('fit',args,ds,flush=True)
    learn(r,node,xs,state)
    metrics,traces=score(env,node,tk,r,state['after'])
    files=['environment.json','bill.json',*traces]
    assert pins(env,m,donor)==lock
    info=dict(job=job,args=args,pins=lock,training=ds,state=state,metrics=metrics,budget=budget,device=meta['device'],
              digests={f:sha(node/f)for f in files})
    print(args,metrics,flush=True)
    if check:
        assert prev==info and job!=os.environ['SLURM_JOB_ID']
        freeze(node/'checked.json',dict(info,receipt=sha(node/'complete.json'),verifier=os.environ['SLURM_JOB_ID']))
    else:freeze(node/'complete.json',info)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='preflight':preflight(*sys.argv[2:])
    elif sys.argv[1]=='run':run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
    elif sys.argv[1]=='check':run(sys.argv[3:],sys.argv[2],True)
    else:raise ValueError(sys.argv[1])

"""Gather trajectories from two deployments of one archived agent per benchmark."""
import os,sys,sqlite3,json,hashlib,gzip
from pathlib import Path
from trace499 import hx
from bxproof import ROOT,load,sha,read,freeze
import same1198 as w
from same1198 import a,b,l,adapter_digest,VIEWS
OUT=ROOT/'results/program/1203'
PLAN=ROOT/'notes/1203_pre.md'
ADAPTER='adapter.safetensors'
def pins(env,m):
    paths=[Path(__file__),PLAN,ROOT/'src/bxproof.py',ROOT/'src/trace499.py',ROOT/'src/qwen_panel.py']
    paths+=[Path(pkg.__file__)for pkg in (w,w.g,w.r97,l,a,a.u,a.ar,a.st,b,b.b,b.b.o,b.o)]
    origin=a.c.pins(m) if env=='alf'else b.pins(m,w.SHOPS[m])
    return {**origin,**{str(p.relative_to(ROOT)):sha(p) for p in paths}}
def parse(args):
    env,m,arm,k=args
    assert env in ('alf','shop')and m in ('o37','qwen3')and arm in ('A','I')and k in ('1','2','3')
    return env,m,arm,{'alf':115400,'shop':117100}[env]+int(k)
def budget(env,m):
    return 4096 if env=='shop'and m=='qwen3'else 5120
def snapshot(node):
    from safetensors.torch import load_file
    t=load_file(str(node/ADAPTER),device='cpu')
    acc=hashlib.sha256()
    for name,y in sorted(t.items()):
        assert str(y.dtype)=='torch.float32'and y.ndim==2 and 8 in y.shape
        acc.update(json.dumps([name,list(y.shape)]).encode())
        acc.update(y.contiguous().numpy().tobytes())
    return t,acc.hexdigest()
def restore(r,node,digest):
    import torch
    from peft import set_peft_model_state_dict,get_peft_model_state_dict
    trained,stamp=snapshot(node)
    assert stamp==digest
    status=set_peft_model_state_dict(r.net,trained)
    assert not status.unexpected_keys
    got=get_peft_model_state_dict(r.net)
    assert set(got)==set(trained)and all(torch.equal(y.detach().cpu(),trained[k])for k,y in got.items())
    r.net.eval()
    assert adapter_digest(r)==digest
def retain(env):
    if env=='alf':
        bank=a.s.a.sample()
        used=[bank[i]for i in load(a.s.LOCK)['common']]
        assert len(used)==len(set(used))==222
        keys=sorted(used,key=lambda k:hx([1203,k]))[:64]
        assert set(keys).isdisjoint(set(a.u.panels()[0])|set(a.st.design()[0]))
        return keys
    used=b.b.o.get(b.b.TEACHER)
    assert len(used)==len(set(x['id']for x in used))==324
    goals={x['id']:x['goal']for x in sorted(used,key=lambda x:hx([1203,x['id']]))[:64]}
    assert set(goals).isdisjoint(set(b.target())|set(b.sh.split('probe')))
    return goals
def acquisition(env):
    if env=='alf':
        keys,design=a.st.design()
        assert design==load(a.st.LOCK)and len(keys)==120
        return keys
    goals=b.sh.split('probe')
    assert len(goals)==384 and set(goals).isdisjoint(b.target())
    return goals
def expert(tk,env,seed,arm):
    if env=='alf':
        return a.c.dataset(tk,seed,'memory','memory','always'if arm=='A'else'never')
    return b.b.dataset(tk,'advised'if arm=='A'else'independent',seed)
def collect(env,node,tk,r,digest):
    metrics={};files=[];keys=acquisition(env)
    if env=='alf':
        for v in VIEWS:
            metrics[v]=a.u.deploy(node,v,keys,v,r,tk)
            if r is not None:assert adapter_digest(r)==digest
            files.append(v+'.jsonl')
    else:
        with b.w.shop()as engine:
            for v in VIEWS:
                metrics[v]=b.b.evaluate(node,engine,keys,v,r,tk)
                if r is not None:assert adapter_digest(r)==digest
                files.append(v+'.jsonl.gz')
        assert engine.summary['n']==2*len(keys)
        assert engine.summary.get('settled',0)==sum(x['checkout']for x in metrics.values())
        assert engine.summary['actions']==sum(x['actions']for x in metrics.values())
    return metrics,files
def recover(env,node,v,keys):
    if env=='alf':
        ref=read(node/(v+'.jsonl'))
        with a.h.pool(3,keys)as engine:
            rows=[x for i in range(0,len(keys),40)for x in a.ar.replay(engine,keys[i:i+40],ref[i:i+40])]
        info=a.ar.stats(rows)
        assert info['tasks']==len(keys)and info['successes']==info['covered']
        return [x for x in rows if x['win']],info
    refs=b.b.readrows(node/(v+'.jsonl.gz'))
    assert [x['key']for x in refs]==list(map(hx,keys))
    source=[dict(id=k,goal=y,cmds=[s['cmd']for s in x['steps']],trace=x['steps'])
            for (k,y),x in zip(keys.items(),refs,strict=True)if x['reward']==1]
    rows=[]
    with b.w.shop()as client:
        for j in range(0,len(source),48):
            subset=source[j:j+48]
            for d,orig in zip(b.b.o.restore(client,subset),subset,strict=True):
                d['legal']=[y['legal']for y in orig['trace']]
                rows.append(d)
    stats=b.o.stats(rows,source)
    assert client.summary==dict(n=len(rows),settled=len(rows),actions=stats['actions'])
    return rows,stats
def bank(env,node,metrics,receipt):
    keys=acquisition(env)
    meta={};ids={}
    for v in VIEWS:
        rows,stats=recover(env,node,v,keys)
        n=metrics[v]['wins']['50'] if env=='alf'else metrics[v]['success']
        ids[v]=[x['key'] if env=='alf'else x['id'] for x in rows]
        assert len(rows)==len(set(ids[v]))==n
        path=node/('wins_'+v+'.jsonl.gz')
        with gzip.open(path,'xt',compresslevel=3)as f:
            for x in rows:print(json.dumps(x,separators=(',',':')),file=f)
        assert b.b.readrows(path)==rows
        meta[v]=dict(n=n,stats=stats,ids=hx(ids[v]),file=sha(path))
        print('verified',v,n,stats,flush=True)
    shared=[k for k in ids['none'] if k in set(ids['cue'])]
    assert shared==[k for k in ids['cue'] if k in set(ids['none'])]
    freeze(node/'histories.json',dict(job=node.name,receipt=receipt,archive=meta,shared=len(shared),
           alignment=hx(shared),verification=os.environ['SLURM_JOB_ID']))
def run(args,job,check):
    env,m,arm,seed=parse(args)
    if not check:w.r97.setup('strict')
    w.configure(env,m)
    node=OUT/job;lock=pins(env,m)
    r,tk,state=w.init(node,m,seed,budget(env,m),check)
    metadata=load(node/'environment.json')
    assert metadata['seed']==seed and metadata['model']==m and metadata['base']==load(ROOT/'env'/(m+'.json'))
    xs,ds=expert(tk,env,seed,arm)
    if check:
        prev=load(node/'complete.json')
        assert prev['training']==ds and prev['pins']==lock and prev['args']==args
    print('fit',args,ds['stats'],flush=True)
    w.learn(r,node,xs,state)
    if not check:
        from peft import get_peft_model_state_dict
        from safetensors.torch import save_file
        save_file({k:t.detach().cpu().contiguous()for k,t in get_peft_model_state_dict(r.net).items()},str(node/ADAPTER))
        restore(r,node,state['after'])
    else:
        assert snapshot(node)[1]==state['after']
    print('snapshot',state['after'],flush=True)
    metrics,traces=collect(env,node,tk,r,state['after'])
    files=['environment.json',ADAPTER,'bill.json',*traces]
    assert pins(env,m)==lock
    data=dict(job=job,args=args,device=metadata['device'],budget=budget(env,m),pins=lock,state=state,
              training=ds,metrics=metrics,digests={f:sha(node/f)for f in files})
    print(args,metrics,flush=True)
    if check:
        assert prev==data and job!=os.environ['SLURM_JOB_ID']
        receipt=sha(node/'complete.json')
        bank(env,node,metrics,receipt)
        freeze(node/'checked.json',dict(data,receipt=receipt,verifier=os.environ['SLURM_JOB_ID']))
    else:freeze(node/'complete.json',data)
def test():
    for env in ('alf','shop'):
        keys=acquisition(env)
        old=retain(env)
        lock=pins(env,'o37')
        assert len(old)==64 and set(keys).isdisjoint(old)
        print(env,len(keys),len(old),hx(old),len(lock),flush=True)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':test()
    elif sys.argv[1]=='run':run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
    elif sys.argv[1]=='check':run(sys.argv[3:],sys.argv[2],True)
    else:raise ValueError(sys.argv[1])

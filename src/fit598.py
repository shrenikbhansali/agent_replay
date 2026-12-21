"""Fit separate executable-call readers from a single released human description per training game."""
import sqlite3,sys,time,os,collections,functools,math
import course597 as data
from course597 import ROOT,Path,hx,sha,put,load,panel,NS,t,lang,lib,own
from schoollm import tokenize
OUT=ROOT/'results/program/598'
def options(m):
    assert m in ('olmo1','olmo7')
    return NS(m=m,seed=data.SEED,batch=8,passes=2,lr=.0001,rank=8)
def pins(m):
    files=[*lang.core.files(m),Path(__file__),data.DOC,data.LOCK,Path(data.__file__),Path(lib.__file__),lib.LOCK,
        Path(panel.__file__),ROOT/'src/seal511.py',Path(lib.audit.__file__),Path(lang.__file__)]
    return dict(files={str(k.resolve().relative_to(ROOT)):sha(k)for k in files},data=data.pins())
def folder(m,job):return ROOT/'runs'/('fit598_'+m+'_'+job)
def name(v,b):return ('W0'if b==0 and v!='T' else v+str(b))
def path(d,v,b):return d/(name(v,b)+'.safetensors')
def series(v):return [0]if v=='W'else list(range(int(v!='T'),7))
def table_for(tr,stages,bank):
    obs=[(r['key'],data.message(r,bank),r['call'])for rows in stages for r in rows]
    assert all(lib.decode(y,bank)for k,x,y in obs)
    out={k:(k,x,y)for k,x,y in tokenize(tr,obs)}
    assert len(out)==len(obs)and all(len(y)<=24 for k,x,y in out.values())
    return out
def reference(a,job):
    d=folder(a.m,job)
    meta=load(d/'sealed.json')
    assert meta['job']==job and load(d/'args.json')==vars(a) and meta['pins']==pins(a.m)
    assert meta['archive']==sha(d/'source.tar.gz')and meta['trace']==sha(d/'traces.json')
    assert meta['env']==sha(d/'environment.json')
    env=load(d/'environment.json')
    assert env['seed']==a.seed and env['model']==load(ROOT/'env'/(a.m+'.json'))and env['target']=='full'and env['rank']==a.rank
    assert set(meta['reports'])=={name(v,b)for v in data.FIT for b in series(v)}
    return d,meta
def access(m,job):
    a=options(m)
    d,meta=reference(a,job)
    z=OUT/m/job/'verified.json'
    doc=load(z);assert doc['job']==job and doc['report']==sha(d/'sealed.json')and doc['runs']==meta['reports']
    return d,meta['reports'],sha(z)
def estimate(a,bank,histories,tr):
    prices={}
    for v in data.FIT:
        stages=data.training(histories,a.m,v)
        x=table_for(tr,stages,bank)
        for i in series(v):
            order,fee=data.schedule(stages,i)
            assert len({k for b in order for k in b})==fee['unique']
            used=[x[k]for b in order for k in b]
            prices[name(v,i)]=dict(fee,steps=len(order),order=hx(order),inputs=sum(len(z[1])for z in used),
                                  outputs=sum(len(z[2])for z in used),max_y=max(len(z[2])for z in used))
    assert len(prices)==26
    return prices
def run(mode,*args):
    start=time.monotonic();assert mode in ('fit','audit','verify')
    if mode=='verify':job,m=args
    else:job=os.environ['SLURM_JOB_ID'];[m]=args
    a=options(m);sig=pins(m)
    bank,histories=data.verified()
    traces={};reports={}
    if mode=='fit':
        import torch
        from lmcore import now
        from schoollm import save,verify,loadweights
        d=folder(m,job);d.mkdir(exist_ok=False,parents=True)
        archive=panel.snapshot(d,sig);put(d/'args.json',vars(a))
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(m,d,a.seed,a.lr);tr=r.tok;r.net.eval()
    else:
        tr=panel.FixedSize(t.tokenizer(m))
        if mode=='audit':
            costs=estimate(a,bank,histories,tr);tr.check()
            print('audited',put(OUT/m/'preflight.json',dict(job=job,config=vars(a),pins=sig,budgets=costs)))
            return
        d,meta=reference(a,job);traces=load(d/'traces.json')
    ready=OUT/m/'preflight.json'
    audit=load(ready);assert audit['pins']==sig and audit['config']==vars(a)
    for v in data.FIT:
        stages=data.training(histories,m,v)
        table=table_for(tr,stages,bank)
        prev='base'
        if mode=='fit':
            r.reset()
            assert all(torch.equal(x,y)for x,y in zip(r.params,r.initial))
        if v in ('D','U','G'):
            prev=reports['W0']['weights']
            assert sha(path(d,'W',0))==prev
            if mode=='fit':loadweights(r,path(d,'W',0))
        for i in series(v):
            tag=name(v,i)
            out=path(d,v,i)
            order,fee=data.schedule(stages,i)
            allowed={x['key']for past in stages[:i+1] for x in past}
            assert all(k in allowed for b in order for k in b)
            if mode=='fit':
                before=now();r.net.eval()
                err=verify(r,[table[k]for k in order[0]])
                log=t.learn(r,table,order,a)
                stamp=save(r,out)
                traces[tag]=dict(steps=log,check=err,seconds=now()-before,weights=stamp)
            q=traces[tag];log=q['steps']
            assert q['check']<.025 and q['seconds']>0 and q['weights']==sha(out)
            t.check(a,table,order,log)
            budget=audit['budgets'][tag]
            assert budget['order']==hx(order)and all(budget[k]==u for k,u in fee.items())
            assert sum(z['n']for z in log)==256 and len(log)==budget['steps']==32
            assert sum(z['inp']for z in log)==budget['inputs']and sum(z['out']for z in log)==budget['outputs']
            reports[tag]=dict(start=prev,weights=q['weights'],history=hx(stages[:i+1]),table=hx([table[k]for k in sorted(allowed)]),
                             budget=budget,padded=sum(z['padded']for z in log),time=q['seconds'])
            prev=q['weights']
            print(mode,tag,fee['unique'],round(q['seconds'],2),round(time.monotonic()-start,2),flush=True)
    assert len(reports)==len(traces)==26 and sig==pins(m)
    if mode=='fit':
        print('sealed',put(d/'sealed.json',dict(job=job,archive=archive,env=sha(d/'environment.json'),trace=put(d/'traces.json',traces),
            cost=sha(ready),pins=sig,reports=reports,seconds=time.monotonic()-start)))
    else:
        tr.check()
        assert reports==meta['reports']and sha(ready)==meta['cost']
        print('verified',put(OUT/m/job/'verified.json',dict(job=job,validator=os.environ['SLURM_JOB_ID'],report=sha(d/'sealed.json'),
                        runs=reports,seconds=time.monotonic()-start)))
        assert access(m,job)[1]==reports
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1:]==['audit','both']:
        for size in ('olmo1','olmo7'):run('audit',size)
    else:run(*sys.argv[1:])

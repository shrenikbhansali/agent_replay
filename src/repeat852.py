"""Rehearsal under five persistence schedules. Generate only after the last update, with two retrievers."""
import sqlite3,sys,time,os
import turn851 as trial
from turn851 import ROOT,Path,panel,hx,sha,put,load,config,gen,t,ARMS
import one846
import serve739
OUT=ROOT/'results/program/852'
def folder(a,j):return ROOT/'runs'/('_'.join(['repeat852',a.m,a.policy,j]))
def dest(a):return OUT/a.m/a.policy
def pins(a):
    s=trial.pins(a.m);p=trial.loc(a.m)
    assert load(p)['sig']==s
    for q in (p,Path(trial.__file__),Path(__file__),Path(one846.__file__),Path(serve739.__file__)):
        s['files'][str(q.resolve().relative_to(ROOT))]=sha(q)
    return s
def origin(a,j):
    d=folder(a,j);s=load(d/'sealed.json')
    assert s['job']==j and s['config']==vars(a)and s['pins']==pins(a)
    assert s['source']==sha(d/'source.tar.gz')and s['env']==sha(d/'environment.json')
    env=load(d/'environment.json')
    assert env['model']==load(ROOT/'env'/(a.m+'.json'))and env['seed']==a.seed and env['rank']==8 and env['target']=='full'
    assert env['gpu']==s['device']and any(x in env['gpu']for x in ('H100','H200'))
    assert s['log']==sha(d/'fit.json')and s['outputs']==sha(d/'outputs.json')
    assert len(s['train'])==len(s['weights'])==4 and all(sha(serve739.path(d,i))==v for i,v in enumerate(s['weights']))
    return d,s
def access(a):
    p=dest(a);c=load(p/'checked.json')
    d,s=origin(a,c['job'])
    assert sha(d/'sealed.json')==c['source']and sha(p/'calls.json')==c['calls']
    return load(p/'calls.json'),s,sha(p/'checked.json')
def main(m,v,j=None):
    train=j is None;job=os.environ['SLURM_JOB_ID'];a=config(m,'0',v)
    tic=time.monotonic();sig=pins(a);manifest=load(trial.loc(m))
    if train:
        import torch
        from schoollm import save,verify
        j=job;d=folder(a,job);d.mkdir(exist_ok=False,parents=True)
        source=panel.snapshot(d,sig)
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(a.m,d,a.seed,a.lr);tr=r.tok
        r.reset();r.net.eval()
        assert all(torch.equal(w,x)for w,x in zip(r.params,r.initial,strict=True))
        assert not any(isinstance(w,torch.nn.modules.dropout._DropoutNd)and w.p for w in r.net.modules())
        assert not getattr(r.net.config,'attention_dropout',0.)
        traces=[];weights=[]
    else:
        d,s=origin(a,j);tr=panel.FixedSize(t.tokenizer(m));traces=load(d/'fit.json')
        assert len(traces)==4
    bills=[]
    for i in range(4):
        table,steps,fee=trial.practice(a,i,trial.cache(tr,i))
        assert fee==manifest['bills'][v][i]
        if train:
            r.net.eval()
            err=verify(r,[table[k]for k in steps[0]])
            rows=t.learn(r,table,steps,a);r.net.eval()
            traces.append(dict(error=err,rows=rows))
            weights.append(save(r,serve739.path(d,i)))
        else:err=traces[i]['error'];rows=traces[i]['rows']
        assert err<.025
        t.check(a,table,steps,rows)
        for q,h in (('inp','inputs'),('out','outputs'),('n','n'),('padded','padded')):
            assert sum(z[q]for z in rows)==fee[h]
        bills.append(fee)
        print('fit'if train else 'check',m,v,i,fee['steps'],fee['padded'],round(time.monotonic()-tic,2),flush=True)
    msgs,routes=trial.questions()
    inspection=manifest['serve']
    assert inspection['data']==hx(msgs) and inspection['index']==hx(routes)
    out=gen.greedy(r,msgs,cap=a.cap,budget=32768)if train else load(d/'outputs.json')
    fees=serve739.totals(msgs,routes,out)
    assert all(fees[k]==u for k,u in inspection.items()if k!='maxin')
    assert sig==pins(a)
    if train:
        print('sealed',put(d/'sealed.json',dict(job=j,config=vars(a),pins=sig,source=source,env=sha(d/'environment.json'),
              device=load(d/'environment.json')['gpu'],log=put(d/'fit.json',traces),train=bills,weights=weights,
              outputs=put(d/'outputs.json',out),fees=fees,elapsed=time.monotonic()-tic)),flush=True)
    else:
        assert bills==s['train']and fees==s['fees']
        data=dict(routes=routes,proposals={k:one846.decode(tr,msg,out[k],a.cap)for k,msg in msgs.items()})
        tr.check();p=dest(a);p.mkdir(parents=True,exist_ok=False)
        print('verified',put(p/'checked.json',dict(job=j,verifier=job,source=sha(d/'sealed.json'),
               calls=put(p/'calls.json',data),elapsed=time.monotonic()-tic)),flush=True)
        assert data==access(a)[0]
if __name__=='__main__':os.umask(0o077);main(*sys.argv[1:])


"""Delayed access to STE weights with release-specific memory. Derived from 728."""
import sqlite3,os,sys,time,collections,json
import delay738 as src
from delay738 import ROOT,Path,gen,load,put,sha,hx,t,panel
OUT=ROOT/'results/program/739'
def config(m,o,v):return src.config(m,o,v)
def pins(a):
    p=src.pins(a.m)
    p['files']['src/serve739.py']=sha(Path(__file__))
    checks=src.OUT/(a.m+".json")
    assert load(checks)["sig"]==src.pins(a.m)
    p["files"][str(checks.relative_to(ROOT))]=sha(checks)
    return p
def folder(a,j):return ROOT/'runs'/('_'.join(['serve739',a.m,a.order,a.policy,j]))
def dest(a):return OUT/a.m/a.order/a.policy
def path(d,i):return d/(str(i+1)+'.safetensors')
def store(a,i):return True
def origin(a,j):
    d=folder(a,j);z=load(d/'sealed.json')
    assert z['job']==j and z['pins']==pins(a)and z['config']==vars(a)
    assert z['code']==sha(d/'source.tar.gz')and z['env']==sha(d/'environment.json')
    env=load(d/'environment.json')
    assert env['seed']==a.seed and env['model']==load(ROOT/'env'/(a.m+'.json'))and env['rank']==a.rank and env['target']=='full'
    assert z['out']==sha(d/'results.json')and len(z['bills'])==4
    assert all((not store(a,i)and h is None)or (store(a,i)and sha(path(d,i))==h)for i,h in enumerate(z['adapters']))
    return d,z
def access(a):
    d=dest(a);p=d/'checked.json';r=load(p)
    logs,z=origin(a,r['job'])
    assert len(z['adapters'])==4 and r['digest']==sha(logs/'sealed.json')and sha(d/'calls.json')==r['calls']
    return load(d/'calls.json'),z,sha(p)
def totals(msgs,routes,out):
    assert set(out)==set(msgs)=={q for r in routes.values()for q in r.values()}
    return dict(distinct=len(msgs),n=len(routes),data=hx(msgs),index=hx(routes),inputs=sum(x['tokens']for x in out.values()),
         outputs=sum(len(x['seq'])for x in out.values()),padded=sum(x['padded']for x in out.values()),width=sum(x['decwidth']for x in out.values()))
def run(mode,*args):
    assert mode in ('train','verify')
    job=os.environ['SLURM_JOB_ID'];tic=time.monotonic()
    if mode=='verify':j,*args=args
    else:j=job
    a=config(*args);stamp=pins(a)
    if mode=='train':
        import torch
        from schoollm import save,verify
        d=folder(a,j);d.mkdir(parents=True,exist_ok=False);code=panel.snapshot(d,stamp)
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(a.m,d,a.seed,a.lr);tr=r.tok
        r.reset();r.net.eval()
        assert all(torch.equal(x,y)for x,y in zip(r.params,r.initial))
        runs=[];adapters=[]
    else:
        d,z=origin(a,j);runs=load(d/'results.json');tr=panel.FixedSize(t.tokenizer(a.m))
        adapters=z['adapters']
    lines=[];bills=[];distinct=0
    for i in range(4):
        table,steps,budget=src.practice(a,i,src.cache(tr,i))
        evidence=load(src.loc(a.m))
        assert evidence["bills"][a.policy][i]==budget
        if mode=='train':
            r.net.eval();test=verify(r,[table[k]for k in steps[0]])
            trace=t.learn(r,table,steps,a)
            r.net.eval()
            adapters.append(save(r,path(d,i))if store(a,i)else None)
        else:test=runs[i]['test'];trace=runs[i]['trace']
        assert test<.025
        t.check(a,table,steps,trace)
        for x,y in (('inp','inputs'),('out','outputs'),('padded','padded')):
            assert sum(q[x]for q in trace)==budget[y]
        assert sum(x['n']for x in trace)==budget['n']
        # Assessment records have no labels. No response is passed to any future training step.
        messages,routes=src.questions(a,i)
        print('weights',a.m,a.policy,i,budget['steps'],round(time.monotonic()-tic,2),flush=True)
        if mode=='train':
            outputs=gen.greedy(r,messages,cap=a.cap,budget=20480 if a.m=="olmo13"else 32768)
        else:outputs=runs[i]['outputs']
        stats=totals(messages,routes,outputs)
        expected=evidence['reads'][i]
        assert {k:stats[k]for k in ('index','data','n','distinct','inputs')}=={k:x for k,x in expected.items()if k!='maxin'}
        if mode=='train':runs.append(dict(test=test,trace=trace,budget=budget,read=stats,outputs=outputs))
        else:
            assert runs[i]['read']==stats and runs[i]['budget']==budget
            proposals={}
            for k,msg in messages.items():
                x=outputs[k];ans=gen.check(tr,msg,x,a.cap)
                assert x['padded']+a.cap<=3950
                stop=x['seq'][-1]==tr.eos_token_id
                interior=x['seq'][:-1]if stop else x['seq']
                plain=tr.decode(interior,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                proposals[k]=dict(text=plain,inputs=x['tokens'],outputs=len(x['seq']),digest=x['digest'],
                                  stopped=stop,special=plain!=ans)
            lines.append(dict(routes=routes,proposals=proposals))
        bills.append(dict(train=budget,ask=stats))
        distinct+=len(messages)
        print(mode,a.m,a.order,a.policy,i+1,budget['n'],len(messages),stats['outputs'],distinct,round(time.monotonic()-tic,2),flush=True)
    assert stamp==pins(a)and len(runs)==len(adapters)==4
    if mode=='train':
        print('sealed',put(d/'sealed.json',dict(job=j,pins=stamp,config=vars(a),code=code,env=sha(d/'environment.json'),
            adapters=adapters,out=put(d/'results.json',runs),bills=bills,elapsed=time.monotonic()-tic)))
    else:
        tr.check()
        assert len(lines)==4 and z['bills']==bills
        loc=dest(a);loc.mkdir(exist_ok=False,parents=True)
        print('verified',put(loc/'checked.json',dict(job=j,verifier=job,digest=sha(d/'sealed.json'),calls=put(loc/'calls.json',lines),
            elapsed=time.monotonic()-tic)))
        assert access(a)[0]==lines
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

"""Change training and serving retrieval separately. Score only after the complete group is sealed."""
import sqlite3,os,sys,time,itertools,collections
import retrieve807 as design
from retrieve807 import ROOT,Path,load,put,sha,hx,config,base,orig,t,panel,gen,AGENTS,FITS,RESTORE,DISPLAYS,slot
OUT=ROOT/'results/program/808'
def dest(a):return OUT/a.m/a.agent
def runfolder(a,j):return ROOT/'runs'/('_'.join(('quality808',a.m,a.agent,j)))
def pins(a):
    p=design.pins(a.m)
    proof=design.loc(a.m);z=load(proof)
    assert z['sig']==p and z['rank']==design.ranks()[1]
    for f in [proof,Path(__file__),Path(design.__file__)]:
        p['files'][str(f.resolve().relative_to(ROOT))]=sha(f)
    return p
def origin(a,j):
    d=runfolder(a,j);s=load(d/'sealed.json')
    assert s['job']==j and s['configuration']==vars(a)and s['pins']==pins(a)
    assert s['env']==sha(d/'environment.json')and s['code']==sha(d/'source.tar.gz')
    env=load(d/'environment.json')
    assert env['model']==load(ROOT/'env'/(a.m+'.json'))and env['seed']==a.seed and env['rank']==a.rank==8 and env['target']=='full'
    assert s['out']==sha(d/'traces.json')and len(s['weights'])==len(s['bills'])==4
    assert set(s['served'])=={slot(j,h)for i in range(4)for j,h in design.observe(i)}
    if a.agent in FITS:
        assert all(sha(base.path(d,i))==w for i,w in enumerate(s['weights']))and s['prior']is None
        models=[base.path(d,i)for i in range(4)]
    else:
        models,_,meta,link=design.prior(a)
        assert meta['adapters']==s['weights']and link==s['prior']==load(design.loc(a.m))['prior'][a.agent]
    return d,s,models
def access(a):
    p=dest(a);r=load(p/'checked.json');d,s,models=origin(a,r['job'])
    assert r['digest']==sha(d/'sealed.json')and r['calls']==sha(p/'calls.json')
    return load(p/'calls.json'),s,r,sha(p/'checked.json')
def decode(tr,msg,x,a):
    text=gen.check(tr,msg,x,a.cap)
    assert x['padded']+a.cap<=3950
    stop=x['seq'][-1]==tr.eos_token_id
    interior=x['seq'][:-1]if stop else x['seq']
    plain=tr.decode(interior,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    return dict(text=text,inputs=x['tokens'],outputs=len(x['seq']),digest=x['digest'],stopped=stop,special=plain!=text)
def run(mode,*args):
    assert mode in ('run','verify')
    job=os.environ['SLURM_JOB_ID'];tic=time.monotonic()
    if mode=='verify':j,*args=args
    else:j=job
    a=config(*args);assert a.agent in AGENTS
    sig=pins(a);proof=load(design.loc(a.m));prior=None
    fresh=a.agent in FITS
    if not fresh:
        paths,old,z0,prior=design.prior(a)
        assert prior==proof['prior'][a.agent]
    if mode=='run':
        import torch
        from schoollm import loadweights,save,verify
        from safetensors.torch import load_file
        d=runfolder(a,j);d.mkdir(exist_ok=False,parents=True);code=panel.snapshot(d,sig)
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(a.m,d,a.seed,a.lr);tr=r.tok
        r.reset();r.net.eval()
        assert all(torch.equal(x,y)for x,y in zip(r.params,r.initial,strict=True))
        traces=[];params=[];batches={}
    else:
        d,sealed,_=origin(a,j)
        x=load(d/'traces.json')
        traces=x['train'];batches=x['batches'];params=sealed['weights']
        tr=panel.FixedSize(t.tokenizer(a.m))
    records={};repeats=collections.Counter();bills=[];serving={}
    for i in range(4):
        table,steps,budget=design.practice(a,i,design.cache(tr,i,'E'if fresh else'W'))
        assert budget==proof['bills'][a.agent][i]
        if mode=='run':
            r.net.eval()
            if fresh:
                test=verify(r,[table[k]for k in steps[0]])
                trace=t.learn(r,table,steps,a);r.net.eval()
                w=save(r,base.path(d,i))
            else:
                assert z0['bills'][i]['train']==budget
                loadweights(r,paths[i]);w=sha(paths[i])
                expected=load_file(str(paths[i]),device='cpu')
                for k,v in r.net.named_parameters():
                    if v.requires_grad:assert torch.equal(v.detach().cpu(),expected.pop(k))
                assert not expected and w==z0['adapters'][i]
                test=None;trace=[]
            params.append(w);traces.append(dict(test=test,trace=trace))
        else:test=traces[i]['test'];trace=traces[i]['trace']
        if fresh:
            assert test<.025
            t.check(a,table,steps,trace)
            assert sum(x['out']for x in trace)==budget['outputs']
        else:
            assert test is None and not trace and z0['bills'][i]['train']==budget and params[i]==z0['adapters'][i]
        bills.append(budget)
        for stage,h in design.observe(i):
            tag=slot(stage,h)
            msgs,routes=design.questions(stage)
            if mode=='run':
                outputs=gen.greedy(r,msgs,cap=a.cap,budget=32768)
                batches[tag]=outputs
            else:outputs=batches[tag]
            stats=base.totals(msgs,routes,outputs)
            assert {key:stats[key]for key in ('data','index','n','distinct','inputs')}=={
                k:v for k,v in proof['asks'][str(stage)].items()if k!='maxin'}
            serving[tag]=stats
            if mode=='verify':
                predictions={k:decode(tr,msg,outputs[k],a)for k,msg in msgs.items()}
                records[tag]=dict(routes=routes,proposals=predictions,weight=params[i],index=i)
                if not fresh and (h=='before'or i==3):
                    assert set(old[i]['routes'])==set(routes)
                    for u,y in routes.items():
                        for view in ('D','RW','LW'):
                            key=y[view];prev=old[i]['routes'][u][view[0]]
                            assert prev==key
                            v=old[i]['proposals'][key];w=predictions[key]
                            assert w['digest']==v['digest']and v['inputs']==w['inputs']
                            repeats['checks']+=1;repeats['same']+=int(v==w)
            print(mode,a.m,a.agent,i,tag,stats['distinct'],stats['outputs'],round(time.monotonic()-tic,2),flush=True)
    assert len(traces)==len(params)==len(bills)==4 and len(serving)==len(batches)==6
    assert sig==pins(a)
    if mode=='run':
        print('sealed',put(d/'sealed.json',dict(job=j,pins=sig,env=sha(d/'environment.json'),code=code,prior=prior,
            configuration=vars(a),weights=params,bills=bills,served=serving,elapsed=time.monotonic()-tic,
            out=put(d/'traces.json',dict(train=traces,batches=batches)))))
    else:
        tr.check()
        assert bills==sealed['bills']and serving==sealed['served']and prior==sealed['prior']
        assert repeats['checks']==(0 if fresh else 2916*3)
        p=dest(a);p.mkdir(parents=True,exist_ok=False)
        print('verified',put(p/'checked.json',dict(job=j,verifier=job,digest=sha(d/'sealed.json'),
            calls=put(p/'calls.json',records),overlap=dict(repeats))))
        assert access(a)[0]==records
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])

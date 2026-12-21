"""Copy the same pre-update adapter at each boundary and apply a single practice block."""
import sqlite3,os,sys,time
import credit773 as design
import loss774
from credit773 import ROOT,Path,hx,sha,put,load,config,src,t,gen,panel,frozen
OUT=ROOT/'results/program/774'
def folder(a,j):return ROOT/'runs'/('_'.join(['fork774',a.m,a.policy,j]))
def dest(a):return OUT/a.m/a.policy
def path(d,i):return d/(str(i)+'.safetensors')
def pins(a):
    sig=design.pins(a.m)
    doc=design.path(a.m)
    z=load(doc)
    assert z['pins']==sig and z['model']==a.m
    for p in map(Path,[__file__,design.__file__,loss774.__file__,doc]):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
def origin(a,j):
    d=folder(a,j);z=load(d/'sealed.json')
    assert z['job']==j and z['pins']==pins(a)and z['config']==vars(a)
    assert z['code']==sha(d/'source.tar.gz')and z['env']==sha(d/'environment.json')
    env=load(d/'environment.json')
    assert env['seed']==a.seed and env['model']==load(ROOT/'env'/(a.m+'.json'))and env['rank']==a.rank and env['target']=='full'
    assert z['out']==sha(d/'results.json')and len(z['bills'])==3
    assert len(z['adapters'])==3 and all(sha(path(d,i+1))==h for i,h in enumerate(z['adapters']))
    return d,z
def access(a):
    d=dest(a);p=d/'checked.json';r=load(p)
    logs,z=origin(a,r['job'])
    assert r['digest']==sha(logs/'sealed.json')and sha(d/'calls.json')==r['calls']
    return load(d/'calls.json'),z,sha(p)
def run(mode,*args):
    assert mode in ('train','verify')
    job=os.environ['SLURM_JOB_ID'];tic=time.monotonic()
    if mode=='verify':j,*args=args
    else:j=job
    a=config(*args);stamp=pins(a);contract=load(design.path(a.m))
    d0,z0,source=design.origin(a.m)
    assert contract['history']==source
    if mode=='train':
        import torch
        from schoollm import save,verify,loadweights
        from safetensors.torch import load_file
        d=folder(a,j);d.mkdir(parents=True,exist_ok=False);code=panel.snapshot(d,stamp)
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(a.m,d,a.seed,a.lr);tr=r.tok
        runs=[];adapters=[]
    else:
        d,z=origin(a,j);runs=load(d/'results.json');tr=panel.FixedSize(t.tokenizer(a.m))
        assert z['history']==source
        adapters=z['adapters']
    lines=[];bills=[]
    for i in range(1,4):
        start,initial=design.start(a.m,i)
        assert initial==contract['serving'][i-1]['initial']
        table,steps,budget,info=design.prepare(tr,i,a.policy)
        assert budget==contract['budgets'][a.policy][i-1]
        if mode=='train':
            # No outgoing weight, gradient or optimizer state can cross between the three interventions.
            r.reset();loadweights(r,start);r.net.eval()
            expected=load_file(str(start),device='cpu')
            for k,v in r.net.named_parameters():
                if v.requires_grad:
                    assert v.grad is None and torch.equal(v.detach().cpu(),expected.pop(k))
            assert not expected
            test=verify(r,[table[k]for k in steps[0]])
            trace=loss774.learn(r,table,steps,a,info)
            r.net.eval()
            adapters.append(save(r,path(d,i)))
        else:test=runs[i-1]['test'];trace=runs[i-1]['trace']
        assert test<.025
        loss774.check(a,table,steps,trace,info,budget)
        for x,y in (('inp','inputs'),('out','outputs'),('padded','padded')):
            assert sum(q[x]for q in trace)==budget[y]
        assert sum(q['n']for q in trace)==budget['new_n']+budget['old_n']
        msgs,routes=design.questions(i)
        print('weights',a.m,a.policy,i,budget['steps'],round(time.monotonic()-tic,2),flush=True)
        if mode=='train':outputs=gen.greedy(r,msgs,cap=a.cap,budget=32768)
        else:outputs=runs[i-1]['outputs']
        stats=frozen.totals(msgs,routes,outputs)
        expected=dict(stage=i+1,initial=initial,messages=stats['data'],routing=stats['index'],reads=hx({k:x['tokens']for k,x in outputs.items()}),
                      n=stats['n'],tokens=stats['inputs'])
        assert contract['serving'][i-1]==expected
        if mode=='train':runs.append(dict(test=test,trace=trace,budget=budget,read=stats,outputs=outputs,start=initial))
        else:
            proof=runs[i-1]
            assert proof['start']==initial and proof['read']==stats and proof['budget']==budget
            proposals={}
            for k,msg in msgs.items():
                x=outputs[k];ans=gen.check(tr,msg,x,a.cap)
                assert x['padded']+a.cap<=3950
                stop=x['seq'][-1]==tr.eos_token_id
                interior=x['seq'][:-1]if stop else x['seq']
                plain=tr.decode(interior,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                proposals[k]=dict(text=plain,inputs=x['tokens'],outputs=len(x['seq']),digest=x['digest'],
                                  stopped=stop,special=plain!=ans)
            lines.append(dict(routes=routes,proposals=proposals))
        bills.append(dict(start=initial,train=budget,ask=stats,original=z0['adapters'][i],matches=adapters[i-1]==z0['adapters'][i]))
        print(mode,a.m,a.policy,i,budget['steps'],len(msgs),stats['outputs'],bills[-1]['matches'],round(time.monotonic()-tic,2),flush=True)
    assert stamp==pins(a)and len(runs)==len(adapters)==3
    if mode=='train':
        print('sealed',put(d/'sealed.json',dict(job=j,pins=stamp,config=vars(a),code=code,env=sha(d/'environment.json'),history=source,
            adapters=adapters,out=put(d/'results.json',runs),bills=bills,elapsed=time.monotonic()-tic)))
    else:
        tr.check()
        assert z['bills']==bills
        loc=dest(a);loc.mkdir(exist_ok=False,parents=True)
        print('verified',put(loc/'checked.json',dict(job=j,verifier=job,digest=sha(d/'sealed.json'),calls=put(loc/'calls.json',lines),
            elapsed=time.monotonic()-tic)))
        assert access(a)[0]==lines
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

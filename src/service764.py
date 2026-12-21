"""Same dialogue requests and newly installed archive on both sides of a service update."""
import sqlite3,sys,os,collections,time
import dialog763 as design
from dialog763 import ROOT,Path,hx,put,sha,load,prev,src,t,gen,panel,config,KNOWN,FRESH
import serve739 as common
OUT=ROOT/'results/program/764'
STATES=('before','after')
def dest(a):return OUT/a.m/a.order/a.policy
def folder(a,j):return ROOT/'runs'/('_'.join(('service764',a.m,a.order,a.policy,j)))
def path(d,i):return d/(str(i)+'.safetensors')
def pins(a):
    z=design.pins(a.m,a.order)
    f=design.path(a.m,a.order)
    assert load(f)['pins']==z
    for p in (Path(__file__),Path(design.__file__),Path(common.__file__),f):z['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return z
def origin(a,j):
    d=folder(a,j);z=load(d/'sealed.json')
    assert z['job']==j and z['pins']==pins(a)and z['args']==vars(a)
    assert z['code']==sha(d/'source.tar.gz')and z['env']==sha(d/'environment.json')
    env=load(d/'environment.json')
    assert env['seed']==a.seed and env['model']==load(ROOT/'env'/(a.m+'.json'))and env['rank']==a.rank and env['target']=='full'
    assert z['evidence']==sha(d/'outputs.json')and len(z['bills'])==len(z['adapters'])==8
    if a.policy in FRESH:
        assert all(sha(path(d,i))==h for i,h in enumerate(z['adapters']))
    else:
        _,__,q,ref=design.source(a.m,a.order,a.policy)
        assert z['parent']==ref and z['adapters']==q['adapters']
    return d,z
def access(a):
    loc=dest(a);f=loc/'checked.json';r=load(f)
    d,z=origin(a,r['job'])
    assert r['digest']==sha(d/'sealed.json')and r['data']==sha(loc/'calls.json')
    return load(loc/'calls.json'),z,sha(f)
def score(mode,r,tr,a,contract,i,messages,routes,near,raw):
    if mode=='run':raw=gen.greedy(r,messages,cap=a.cap,budget=26624)
    stats=common.totals(messages,routes,raw)
    p=dict(i=i,messages=stats['data'],routes=stats['index'],pairs=hx(near),tokens=hx({k:x['tokens']for k,x in raw.items()}),
        distinct=stats['distinct'],queries=stats['n'],maxin=max(x['tokens']for x in raw.values()),inputs=stats['inputs'])
    assert p==contract['questions'][i-1]
    lines={}
    if mode=='verify':
        for k,msg in messages.items():
            x=raw[k];ans=gen.check(tr,msg,x,a.cap)
            stop=x['seq'][-1]==tr.eos_token_id
            interior=x['seq'][:-1]if stop else x['seq']
            plain=tr.decode(interior,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            assert x['padded']+a.cap<=3950
            lines[k]=dict(text=plain,inputs=x['tokens'],outputs=len(x['seq']),digest=x['digest'],stopped=stop,special=plain!=ans)
    return raw,stats,lines
def run(mode,*args):
    job=os.environ['SLURM_JOB_ID'];tic=time.monotonic()
    assert mode in ('run','verify')
    if mode=='verify':j,*args=args
    else:j=job
    a=config(*args);stamp=pins(a);contract=load(design.path(a.m,a.order))
    old=a.policy in KNOWN;parent=None
    if old:
        prevd,original,z0,parent=design.source(a.m,a.order,a.policy)
        assert parent==contract['sources'][a.policy]
    if mode=='run':
        import torch
        from schoollm import verify,save,loadweights
        d=folder(a,j);d.mkdir(exist_ok=False,parents=True);code=panel.snapshot(d,stamp)
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(a.m,d,a.seed,a.lr);tr=r.tok
        r.reset();r.net.eval()
        assert all(torch.equal(x,y)for x,y in zip(r.params,r.initial))
        outputs=[];adapters=[]
    else:
        r=None;d,z=origin(a,j);tr=panel.FixedSize(t.tokenizer(a.m));outputs=load(d/'outputs.json');adapters=z['adapters']
        assert parent==z['parent']
    lines=[];bills=[]
    for i in range(8):
        table,order,budget=design.prepare(tr,a,i)
        assert contract['history'][a.policy][i]==budget
        record={}if mode=='run'else outputs[i]
        ask={};views={}
        if i:
            msgs,routes,near=design.questions(a.order,i)
            out,ask['before'],views['before']=score(mode,r,tr,a,contract,i,msgs,routes,near,record.get('before'))
            if mode=='run':record['before']=out
        if old:
            p=prev.path(prevd,i)
            assert sha(p)==z0['adapters'][i]
            if mode=='run':
                r.reset();loadweights(r,p);r.net.eval()
                adapters.append(z0['adapters'][i])
        else:
            if mode=='run':
                r.net.eval();q=verify(r,[table[k]for k in order[0]])
                trace=t.learn(r,table,order,a);r.net.eval()
                adapters.append(save(r,path(d,i)));record.update(check=q,trace=trace)
            assert record['check']<.025
            t.check(a,table,order,record['trace'])
            for x,y in (('inp','inputs'),('out','outputs'),('padded','padded')):
                assert sum(q[x]for q in record['trace'])==budget[y]
        if i:
            out,ask['after'],views['after']=score(mode,r,tr,a,contract,i,msgs,routes,near,record.get('after'))
            if mode=='run':record['after']=out
            for k in ('data','index','n','distinct','inputs','padded'):assert ask['before'][k]==ask['after'][k]
            if mode=='verify':
                assert all(views['after'][k]['digest']==views['before'][k]['digest']for k in msgs)
                lines.append(dict(routes=routes,near=near,answers=views))
        assert set(record)==(set()if old else {'check','trace'})|(set(STATES)if i else set())
        bills.append(dict(weight=adapters[i],start=adapters[i-1]if i else'base',train=budget,ask=ask))
        if mode=='run':outputs.append(record)
        print(mode,a.m,a.order,a.policy,i+1,budget['n'],sum(t['distinct']for t in ask.values()),round(time.monotonic()-tic,1),flush=True)
    assert len(outputs)==len(adapters)==len(bills)==8 and stamp==pins(a)
    if mode=='run':
        print('sealed',put(d/'sealed.json',dict(job=j,code=code,args=vars(a),pins=stamp,parent=parent,env=sha(d/'environment.json'),
              adapters=adapters,evidence=put(d/'outputs.json',outputs),bills=bills,seconds=time.monotonic()-tic)))
    else:
        tr.check()
        assert z['bills']==bills and len(lines)==7
        q=dest(a);q.mkdir(exist_ok=False,parents=True)
        print('verified',put(q/'checked.json',dict(job=j,verifier=job,digest=sha(d/'sealed.json'),data=put(q/'calls.json',lines),
               elapsed=time.monotonic()-tic)))
        assert access(a)[0]==lines
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

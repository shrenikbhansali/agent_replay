"""Sequential, per-domain tool selection with closed readouts. Uses no probe labels."""
import sqlite3,sys,os,time,collections,math,tarfile
import route703 as prot
from route703 import engine,release,ROOT,Path,hx,put,sha,load,SEED,DS,PLAN
OUT=ROOT/'results/program/704'
def config(m,v,block):
    assert m in ('olmo1','olmo7')and v in list(prot.CELLS)
    assert block and list(block)==sorted(set(block))and all(k in '01234567'for k in block)
    return dict(m=m,policy=v,block=block,seed=SEED,peak=.0001,passes=2,rank=8,labels=list(engine.LABELS))
def dest(a):return OUT/a['m']/a['policy']/a['block']
def folder(a,j):return ROOT/'runs'/('_'.join(['evolve704',a['m'],a['policy'],a['block'],j]))
def stamp(m,test):
    sig=prot.source(m)
    path=prot.OUT/(m+'.json')
    assert load(path)['code']==sig
    result=engine.OUT/m/test/'verified.json';comp=load(result)
    assert comp['code']==sha(Path(engine.__file__))and comp['source']==sha(release.LOCK)and comp['job']==test
    for p in (Path(__file__).resolve(),path,result):
        sig[str(p.relative_to(ROOT))]=sha(p)
    return sig
def stats(trace):
    return dict(loss=sum(x['loss']for x in trace),maxnorm=max((x['norm']for x in trace),default=0.))
def update(r,pairs,groups,rate):
    import torch
    from schoollm import adjust
    r.opt=None
    if not groups:return []
    r.opt=torch.optim.AdamW(r.params,lr=rate,weight_decay=.01,fused=True)
    r.net.train();trace=[]
    for step,group in enumerate(groups):
        lr=adjust(step,len(groups),rate)
        for owner in r.opt.param_groups:owner['lr']=lr
        r.opt.zero_grad(set_to_none=True)
        total=torch.zeros((),device='cuda')
        n=0;tokens=0;calls=0
        for k in group:
            item,ys=pairs[k];z=sum(ys);assert 0<z<len(ys)
            for start,end,part in engine.chunks(item):
                logits=engine.score(r,part)
                raw=torch.as_tensor(ys[start:end],dtype=torch.float32,device='cuda')
                w=.5*(raw/z+(1-raw)/(len(ys)-z))/len(group)
                loss=(w*torch.nn.functional.binary_cross_entropy_with_logits(logits,raw,reduction='none')).sum()
                loss.backward()
                total+=loss.detach()
                n+=end-start;tokens+=len(part[0])+sum(len(t)for t in part[1]);calls+=1
        g=float(torch.nn.utils.clip_grad_norm_(r.params,1.,error_if_nonfinite=True))
        r.opt.step()
        trace.append(dict(ids=group,n=n,tokens=tokens,calls=calls,loss=float(total),norm=g,lr=lr))
    r.opt.zero_grad(set_to_none=True);r.net.eval()
    return trace
def validate(trace,fee,groups,rate):
    from schoollm import adjust
    assert len(trace)==len(groups)==fee['steps']
    for k,(g,x)in enumerate(zip(groups,trace,strict=True)):
        assert x['lr']==adjust(k,len(groups),rate)and x['ids']==g
        assert math.isfinite(x['norm'])and math.isfinite(x['loss'])and min(x['norm'],x['loss'])>=0
    for here,there in [('n','decisions'),('tokens','packed'),('calls','calls')]:
        assert sum(row[here]for row in trace)==fee[there]
def evaluate(r,requests):
    import torch
    r.net.eval()
    with torch.no_grad():return {u:engine.packed(r,item).tolist()for u,item in requests.items()}
def opening(a,j):
    p=folder(a,j);record=load(p/'sealed.json')
    assert record['job']==j and record['config']==a and record['pins']==stamp(a['m'],record['test'])
    assert record['code']==sha(p/'snapshot.tar.gz')and record['env']==sha(p/'environment.json')and record['data']==sha(p/'run.json')
    env=load(p/'environment.json')
    assert env['model']==load(ROOT/'env'/(a['m']+'.json'))and env['rank']==8 and env['target']=='full'
    assert env['seed']==a['seed']and env['choices']==list(engine.LABELS)
    assert [env['ids']]==[[y[0]for y in load(prot.LOCK)['proof'][a['m']]['labels']]]
    assert set(record['weights'])==({d+str(f)for d in a['block']for f in (0,1)}if a['policy']not in 'BZ'else set())
    for k,v in record['weights'].items():assert v==sha(p/(k+'.safetensors'))
    return p,record
def access(a):
    q=dest(a)/'verified.json';z=load(q)
    p,r=opening(a,z['job'])
    assert sha(p/'sealed.json')==z['receipt']and z['results']==sha(dest(a)/'decisions.json')
    return load(dest(a)/'decisions.json'),sha(q),r
def run(mode,*args):
    tic=time.monotonic();job=os.environ['SLURM_JOB_ID']
    assert mode in ('fit','confirm')
    if mode=='fit':j=job;test,*args=args
    else:
        j,*args=args;p,record=opening(config(*args),j);test=record['test']
    a=config(*args);m=a['m'];v=a['policy'];p=folder(a,j)
    pins=stamp(m,test);prescribed=load(prot.OUT/(m+'.json'))['digest']
    if mode=='fit':
        import torch
        from schoollm import save
        p.mkdir(parents=True,exist_ok=False)
        with tarfile.open(p/'snapshot.tar.gz','x:gz')as f:
            for name,h in pins.items():
                assert sha(ROOT/name)==h
                f.add(ROOT/name,arcname=name,recursive=False)
        r=engine.actor(m,p,a['seed']);t=r.tok
        weights={};records={};bench=engine.selftest(r)
    else:
        records=load(p/'run.json')
        t=engine.tokenize(m)
    decisions={};ledger=[]
    for c in a['block']:
        d=DS[int(c)]
        for fold in (0,1):
            state=c+str(fold)
            if mode=='fit':
                r.reset();r.net.eval()
                assert all(torch.equal(p0,p1)for p0,p1 in zip(r.params,r.initial,strict=True))
            for s in range(1,len(PLAN[d][0])+1):
                key=f'{d}/{fold}/{s}/{v}';t0=time.monotonic()
                pairs,groups,fee=prot.prepare(t,d,fold,s,v)
                if mode=='fit':
                    trace=update(r,pairs,groups,a['peak']);dur=time.monotonic()-t0
                else:trace=records[key]['trace']
                validate(trace,fee,groups,a['peak'])
                requests,keys,bill=prot.questions(t,d,fold,s,v)
                assert hx([fee,bill])==prescribed[key]
                if mode=='fit':
                    scores=evaluate(r,requests)
                    records[key]=dict(trace=trace,fee=fee,read=bill,scores=scores,learn_s=dur,total_s=time.monotonic()-t0)
                raw=records[key]
                assert raw['fee']==fee and raw['read']==bill and raw['total_s']>=raw['learn_s']>=0
                assert set(requests)==set(raw['scores'])
                assert all(len(z)==fee['width']and all(math.isfinite(p)for p in z)for z in raw['scores'].values())
                decisions[key]={k:{label:raw['scores'][code]for label,code in aliases.items()}for k,aliases in keys.items()}
                ledger.append(dict(key=key,d=d,fold=fold,stage=s,fee=fee,read=bill,**stats(trace),learn_s=raw['learn_s'],total_s=raw['total_s']))
                print(mode,m,v,d,fold,s,len(groups),len(requests),fee['packed'],bill['packed'],round(time.monotonic()-tic,2),flush=True)
            if mode=='fit' and v not in 'BZ':weights[state]=save(r,p/(state+'.safetensors'))
    assert set(records)==set(decisions)and stamp(m,test)==pins
    if mode=='fit':
        z=dict(job=j,test=test,pins=pins,config=a,code=sha(p/'snapshot.tar.gz'),data=put(p/'run.json',records),
            env=sha(p/'environment.json'),selftest=bench,weights=weights,ledger=ledger,elapsed=time.monotonic()-tic)
        print('sealed',put(p/'sealed.json',z))
    else:
        t.check()
        assert record['ledger']==ledger
        d=dest(a)
        print('verified',put(d/'verified.json',dict(job=j,verifier=job,receipt=sha(p/'sealed.json'),results=put(d/'decisions.json',decisions))))
        assert access(a)[0]==decisions
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])


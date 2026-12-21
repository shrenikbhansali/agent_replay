"""Sequential, per-domain tool selection with closed readouts. Uses no probe labels."""
import sqlite3,sys,os,time,collections,math,tarfile
import route703 as prot
import swap714 as aux
from route703 import engine,release,ROOT,Path,hx,put,sha,load,SEED,DS,PLAN
OUT=ROOT/'results/program/715'
def config(m,v,block):
    assert m in ('olmo1','olmo7')and v in list(aux.STYLES)
    assert block and list(block)==sorted(set(block))and all(k in '01234567'for k in block)
    return dict(m=m,policy=v,block=block,seed=SEED,peak=.0001,passes=2,rank=8,labels=list(engine.LABELS))
def dest(a):return OUT/a['m']/a['policy']/a['block']
def folder(a,j):return ROOT/'runs'/('_'.join(['rect715',a['m'],a['policy'],a['block'],j]))
def stamp(m,test):
    sig=prot.source(m)
    path=prot.OUT/(m+'.json')
    assert load(path)['code']==sig
    result=engine.OUT/m/test/'verified.json';comp=load(result)
    assert comp['code']==sha(Path(engine.__file__))and comp['source']==sha(release.LOCK)and comp['job']==test
    assert load(aux.VER)["pins"]==aux.pins()
    sig.update(aux.pins())
    for p in (aux.VER,Path(__file__).resolve(),path,result):
        sig[str(p.relative_to(ROOT))]=sha(p)
    return sig
def stats(trace):
    return dict(loss=sum(x['loss']for x in trace),maxnorm=max((x['norm']for x in trace),default=0.))
def update(r,pairs,groups,rate,policy,doc):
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
        n=0;tokens=0;calls=0;matrix=[]
        for k in group:
            item,ys=pairs[k]
            logits=engine.packed(r,item)
            matrix.append(logits)
            cost=engine.costs(item)
            n+=len(logits);tokens+=cost['packed'];calls+=cost['calls']
        full=torch.stack(matrix)
        loss,base,extra=aux.extract(policy,full,group,doc)
        loss.backward()
        g=float(torch.nn.utils.clip_grad_norm_(r.params,1.,error_if_nonfinite=True))
        r.opt.step()
        line=dict(ids=group,n=n,tokens=tokens,calls=calls,loss=float(loss.detach()),norm=g,lr=lr,
             base=float(base.detach()),extra=float(extra.detach())if extra is not None else None)
        trace.append(line)
        del full,loss,base,extra,matrix,logits
    r.opt.zero_grad(set_to_none=True);r.net.eval()
    return trace
def coupled(trace,policy,doc,groups,pairs):
    assert len(trace)==len(groups)
    for row,keys in zip(trace,groups,strict=True):
        a,b=aux.witness(keys,doc)
        for k in keys:
            assert tuple(i for i,x in enumerate(pairs[k][1])if x)==doc[k][1]
        e=row['extra'];base=row['base']
        assert math.isfinite(base)and base>=0
        if policy in 'DRUV'and a and b:
            assert math.isfinite(e)and e>=0 and abs(row['loss']-(.75*base+.25*e))<1e-5
        else:assert e is None and row['loss']==base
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
    decisions={};ledger=[];proof=load(aux.VER)['lookup']
    for c in a['block']:
        d=DS[int(c)]
        for fold in (0,1):
            state=c+str(fold)
            if mode=='fit':
                r.reset();r.net.eval()
                assert all(torch.equal(p0,p1)for p0,p1 in zip(r.params,r.initial,strict=True))
            for s in range(1,len(PLAN[d][0])+1):
                key=f'{d}/{fold}/{s}/{v}';t0=time.monotonic()
                pairs,groups,fee=prot.prepare(t,d,fold,s,'C')
                ref=f'{d}/{fold}/{s}'
                doc=aux.support(d,fold,s)
                assert hx(doc)==proof[ref]['keys']
                assert hx([(g,*aux.witness(g,doc))for g in groups])==proof[ref]['signature']
                if mode=='fit':
                    trace=update(r,pairs,groups,a['peak'],v,doc);dur=time.monotonic()-t0
                else:trace=records[key]['trace']
                validate(trace,fee,groups,a['peak'])
                coupled(trace,v,doc,groups,pairs)
                requests,keys,bill=prot.questions(t,d,fold,s,'C')
                assert hx([fee,bill])==prescribed[ref+'/C']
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



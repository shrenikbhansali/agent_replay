"""Use the cost of omitted scoring passes for more ordinary rehearsal."""
import sqlite3,os,sys,time,collections,math
import verify557 as check
from verify557 import up,ROOT,Path,sha,hx,put,load,parser,flow,DS,t
DOC=ROOT/'notes/567_pre.md'
OUT=ROOT/'results/program/567'
def config(m,draw,order,policy,initial):
    a=up.config(m,draw,order,'U',initial)
    assert policy in ('V','J')
    a.policy=policy
    a.factor=dict(V=2,J=3)[policy]
    return a
def tag(a):return '_'.join(['spend567',a.m,a.draw,a.order,a.policy])
def folder(a):return OUT/a.m/('bank'+a.draw)/a.order/a.policy
def path(a,job):return ROOT/'runs'/(tag(a)+'_'+job)
def files(m):return [*up.files(m),check.DOC,Path(check.__file__),DOC,Path(__file__)]
def pins(m):return {p.name:sha(p)for p in files(m)}
def lock_u(a):
    o=up.config(a.m,a.draw,a.order,'U',a.initial)
    stamp=load(up.folder(o)/'checked.json')
    root,pin=check.locked(o,stamp['job'])
    assert load(root/'args.json')==vars(o)
    return root,pin
def samples(a,i,rows):
    sources=collections.defaultdict(list)
    for k,x in rows.items():sources[x['domain'],x['prior']].append(k)
    chosen={};slots=[]
    for d,cap in up.CAP.items():
        n=cap*a.factor
        counts=[3*n//4,n//4]
        if not sources[d,0]:counts=[0,n]
        if not sources[d,1]:counts=[n,0]
        for part,num in enumerate(counts):
            label=d+str(part)
            group=sources[d,part];take=[]
            assert group or num==0
            circle=0
            while len(take)<num:
                queue=sorted(group,key=lambda k:(up.race(a,i,k,circle,1.),k))
                take.extend(queue[:num-len(take)])
                circle+=1
            slots.extend((label,j,k)for j,k in enumerate(take))
            chosen[label]=dict(n=num,available=len(group),unique=len(set(take)),goals=len({rows[k]['case']for k in take}),keys=take)
    batches=[]
    for epoch in range(a.passes):
        picks=[k for s,j,k in sorted(slots,key=lambda x:hx(['556/slot',a.seed,i,epoch,*x[:2]]))]
        batches.extend(picks[j:j+a.batch]for j in range(0,len(picks),a.batch))
    assert len(batches)==48*a.factor and all(len(b)==a.batch for b in batches)
    return batches,chosen
def fit(a,block,data,scores):
    if a.policy=='V':return up.calibrate(block,up.proxy(data,scores))
    assert a.policy=='J'and scores is None
    return {d:dict(block[d]['programs'],deploy=block[d]['programs']['H'],default=True)for d in DS}
def learn(a,i,r,where):
    from lmcore import now
    from schoollm import save
    where.mkdir()
    block=up.block_at(a,i)
    rows,data=up.variables(block)
    begin=now()
    order,chosen=samples(a,i,rows)
    first=now()
    trace=t.learn(r,data,order,a)
    r.net.eval()
    stop=now();t.check(a,data,order,trace)
    adapter=save(r,where/'adapter.safetensors')
    middle=now();scores=up.shadow(r,data)if a.policy=='V'else None
    last=now()
    current=fit(a,block,data,scores)
    doc=dict(stage=i,data=hx(block),policy=put(where/'list.json',current),net=adapter,post=put(where/'post.json',scores),
             selected=put(where/'selected.json',chosen),trace=put(where/'trace.json',trace),
             time=dict(score=last-middle,train=stop-first,total=now()-begin))
    print('stage',i,len(order),adapter[:10],round(doc['time']['total'],2),flush=True)
    return put(where/'receipt.json',doc)
def run(*args):
    import torch
    from lmcore import now
    from schoollm import verify
    parser.prepare();a=config(*args)
    job=os.environ['SLURM_JOB_ID'];tic=now()
    lock=sha(up.mesh(a));sig=pins(a.m)
    dest,r,proof=up.init_reader(a,files(a.m),tag(a))
    verdict=verify(r,list(up.variables(up.block_at(a,1))[1].values()))
    r.net.eval()
    print('begin',proof[:12],verdict,round(now()-tic,1),flush=True)
    steps=[learn(a,i,r,dest/str(i))for i in range(1,7)]
    assert lock==sha(up.mesh(a)) and sig==pins(a.m)
    print('done',put(dest/'complete.json',dict(job=job,pins=sig,steps=steps,source=proof,
               lock=lock,verify=verdict,seconds=now()-tic,memory=torch.cuda.max_memory_allocated()/2**20)))
def locked(a,job):
    parser.prepare();root=path(a,job)
    cert=folder(a)/'checked.json'
    z=load(cert);raw=load(root/'complete.json')
    assert job==z['job']==raw['job']and z['proof']==raw['pins']==pins(a.m)
    assert raw['lock']==sha(up.mesh(a))and z['complete']==sha(root/'complete.json')
    assert len(z['stages'])==len(raw['steps'])==6
    return root,sha(cert)
def asset(a,job,i):
    root,pin=locked(a,job);end=load(root/'complete.json')
    assert type(i)==int and i in range(7)
    if i==0:
        wt,src=up.start(a);assert src==end['source']
        return wt,up.base(a),pin
    where=root/str(i);cert=where/'receipt.json'
    assert sha(cert)==end['steps'][i-1]
    v=load(cert);assert v['stage']==i
    wt=where/'adapter.safetensors';code=where/'list.json'
    assert v['net']==sha(wt)and v['policy']==sha(code)
    return wt,load(code),pin
def review(job,*args):
    from schoollm import stepsizes
    parser.prepare();a=config(*args)
    tic=time.monotonic();sig=pins(a.m);root=path(a,job);raw=load(root/'complete.json')
    assert raw['job']==job and sig==raw['pins']==load(root/'hashes.json')
    assert load(root/'args.json')==vars(a)
    assert raw['lock']==sha(up.mesh(a))and raw['source']==up.start(a)[1]and len(raw['steps'])==6
    assert math.isfinite(raw['verify'])and raw['verify']<.025
    env=load(root/'environment.json')
    assert env['rank']==a.rank and env['seed']==a.seed and env['model']==load(ROOT/f'env/{a.m}.json')and env['target']=='full'
    for name,digest in sig.items():assert sha(root/'code'/name)==digest
    u,upin=lock_u(a)
    stages=[]
    for i,pin in enumerate(raw['steps'],1):
        block=up.block_at(a,i)
        rows,data=up.variables(block);order,chosen=samples(a,i,rows)
        where=root/str(i)
        assert sha(where/'receipt.json')==pin
        doc=load(where/'receipt.json')
        assert doc['data']==hx(block)and doc['stage']==i and doc['net']==sha(where/'adapter.safetensors')
        for name,key in [('post','post'),('trace','trace'),('list','policy'),('selected','selected')]:
            assert doc[key]==sha(where/(name+'.json'))
        assert load(where/'selected.json')==chosen
        same=u/str(i);base=load(same/'receipt.json')
        assert sha(same/'receipt.json')==load(u/'complete.json')['steps'][i-1]
        assert base['data']==hx(block)and sha(same/'selected.json')==base['selected']
        selected=load(same/'selected.json');nums={};pairs={}
        for label,item in chosen.items():
            keys=item['keys'];orig=selected[label]['keys']
            assert len(orig)*a.factor==len(keys)and keys[:len(orig)]==orig
            assert item['unique']==min(len(keys),item['available'])
            nums[label]={k:v for k,v in item.items()if k!='keys'}
            pairs[label]=hx(keys)
        trace=load(where/'trace.json')
        t.check(a,data,order,trace)
        paid=collections.Counter()
        for x in trace:paid.update({k:x[k]for k in ('n','inp','out','padded')})
        assert paid['n']==a.factor*768
        scores=load(where/'post.json');charge=0
        if a.policy=='V':
            charge=sum(len(z)*(max(len(x)+len(y)for k,x,y in z)-1)for z in stepsizes(
                sorted(data.values(),key=lambda row:len(row[1])+len(row[2])),14336))
            assert scores['padded']==charge
        else:assert scores is None
        assert load(where/'list.json')==fit(a,block,data,scores)
        stages.append(dict(step=i,score=charge,samples=pairs,choices=nums,weight=doc['net'],
                    policy=doc['policy'],time=doc['time'],**paid))
        print('verified',i,paid['n'],paid['padded'],charge,round(time.monotonic()-tic,1),flush=True)
    dest=folder(a);dest.mkdir(exist_ok=False,parents=True)
    proof=put(dest/'checked.json',dict(complete=sha(root/'complete.json'),proof=sig,job=job,uniform=upin,
        validator=os.environ['SLURM_JOB_ID'],seconds=time.monotonic()-tic,stages=stages))
    for i in range(7):assert asset(a,job,i)[2]==proof
    print('done',proof)
if __name__=='__main__':
    os.umask(0o077)
    {'train':run,'review':review}[sys.argv[1]](*sys.argv[2:])

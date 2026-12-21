"""Sequential supervised rehearsal and per-actor refitting. Inputs are training histories only."""
import sqlite3,os,sys,collections,time,math
from types import SimpleNamespace as NS
import flow555 as flow
from flow555 import ROOT,Path,sha,hx,put,load,t,parser,grow,c,DS,prediction,src
DOC=ROOT/'notes/556_pre.md'
OUT=ROOT/'results/program/556'
CAP={'home':192,'grid':112,'shop':80}
def config(m,draw,order,policy,initial):
    assert m in t.NAMES and draw.isdigit()and int(draw)>0 and order in ('I','B','R')
    assert policy in ('U','E','G','N','W','A')and initial.isdigit()
    return NS(m=m,draw=draw,order=order,policy=policy,initial=initial,lr=.00005,batch=16,passes=2,seed=10556+int(draw),rank=8)
def tag(a):return '_'.join(['update556',a.m,a.draw,a.order,a.policy])
def path(a,job):return ROOT/'runs'/(tag(a)+'_'+job)
def folder(a):return OUT/a.m/('bank'+a.draw)/a.order/a.policy
def files(m):return [*flow.files(m),Path(__file__),DOC]
def pins(m):return {p.name:sha(p)for p in files(m)}
def start(a):
    ori=t.opts(a.m,'U','1')
    d=t.receipt(ori,a.initial)
    return d/'adapter.safetensors',sha(d/'complete.json')
def mesh(a):return flow.stagepath(a.m,a.draw,a.order)/'lock.json'
def block_at(a,stage):return flow.obtain(a.m,a.draw,a.order,stage)
def base(a):
    programs=flow.verify_source(a.m,a.draw,a.order)['initial']
    return {d:dict(H=programs[d],deploy=programs[d],default=True)for d in DS}
def variables(block):
    rows={v['id']:v for d in DS for v in block[d]['rows']}
    data={v[0]:v for d in DS for v in block[d]['xy']}
    assert set(rows)==set(data) and len(rows)==sum(len(block[d]['rows'])for d in DS)
    return rows,data
def shadow(r,data):
    raw,cost=prediction.scoretokens(r,list(data.values()),tokens=14336)
    return dict(padded=cost,outputs=raw)
def proxy(data,stamp):
    values=stamp['outputs'];assert set(data)==set(values)
    out={}
    for k,(_,x,y)in data.items():
        entry=values[k];lp=entry['logp'];top=entry['modes']
        assert entry['ids']==hx([x,y]) and len(lp)==len(top)==len(y)>=2
        assert all(type(v)==int and v>=0 for v in top)
        assert all(math.isfinite(a)and a<=0 for a in lp)
        out[k]=(math.exp(sum(lp[:-1])),int(top[:-1]==y[:-1]))
    return out
def propose(lists,r):
    return flow.fallback(lists['deploy'],r)if lists['default']else grow.act(lists['deploy'],r)
def weight(v,p,b):
    assert b in (0,1)and 0<=p<=1
    if v=='G':return .25+.75*(1-p)*(1-b)
    if v=='E':return .25+.75*(1-p)
    if v=='W':return .25+.75*(1-b)
    assert v in ('A','U','N')
    return 1.
def race(a,stage,k,circle,w):
    h=int(hx(['556/sample',a.seed,stage,circle,k])[:13],16)
    u=(h+.5)/2**52
    assert 0<u<1 and 0<w<=1
    return -math.log(u)/w
def choices(a,stage,rows,values,previous):
    pools=collections.defaultdict(list);info={};selected={};slots=[]
    for k,x in rows.items():
        d=x['domain'];p,exact=values[k];cmd=propose(previous[d],x);b=int(cmd==x['target'])
        info[k]=dict(match=exact,p=p,b=b,fired=int(cmd is not None),w=weight(a.policy,p,b))
        pools[d,x['prior']].append(k)
    for d,n in CAP.items():
        replay=0 if a.policy=='N'else n//4
        size=[n-replay,replay]
        if a.policy=='A':size=[len(pools[d,j])for j in range(2)]
        elif not pools[d,0]:size=[0,n]
        elif not pools[d,1]:size=[n,0]
        for part,num in enumerate(size):
            pool=pools[d,part];label=d+str(part);pick=[]
            assert pool or num==0,(d,n,part,num)
            circle=0
            while len(pick)<num:
                order=sorted(pool,key=lambda k:(race(a,stage,k,circle,info[k]['w']),k))
                pick.extend(order[:num-len(pick)]);circle+=1
            slots.extend((label,i,k)for i,k in enumerate(pick))
            selected[label]=dict(n=num,available=len(pool),unique=len(set(pick)),goals=len({rows[k]['case']for k in pick}),
                supported=sum(info[k]['b']for k in pick),matches=sum(info[k]['match']for k in pick),
                fired=sum(info[k]['fired']for k in pick),keys=pick)
    batches=[]
    for epoch in range(a.passes):
        # Common permutations of slots, independent of the sampled keys.
        keys=[k for label,i,k in sorted(slots,key=lambda t:hx(['556/slot',a.seed,stage,epoch,*t[:2]]))]
        batches.extend(keys[j:j+a.batch]for j in range(0,len(keys),a.batch))
    if a.policy!='A':
        assert len(batches)==48 and all(len(v)==16 for v in batches)
    else:assert set(keys)==set(rows)and len(keys)==len(rows)
    return batches,selected,info
def calibrate(block,values):
    out={}
    for d in DS:
        x=block[d]['rows']
        n=max(r['i']for r in x)+1
        good=[values[r['id']][1]for r in x]
        result=dict(block[d]['programs'],default=False)
        for key,use in [('deploy',True),('plain',False)]:
            cases=grow.seq(x,use);packed=grow.packed(cases,n);mask=grow.maskof(cases,good)
            rules=grow.fit(packed,mask);grow.verify_fit(rules,x,good)
            assert len(rules)<=48
            if use:assert grow.fit(packed,0)==result['Q']
            else:assert not any(h['selector'].startswith('case/')for h in rules)
            result[key]=rules
        out[d]=result
    return out
def describe(block,values,policy):
    result={}
    for d in DS:
        stats=collections.Counter()
        for x in block[d]['rows']:
            p,match=values[x['id']];cmd=propose(policy[d],x);hit=cmd is not None
            right=int(cmd==x['target'])if hit else match
            stats.update(dict(n=1,fired=int(hit),actor=match,after=right,
                     gain=int(right and not match),lost=int(match and not right)))
        assert stats['after']==stats['actor']+stats['gain']-stats['lost']
        stats.update(dict(slots=len(policy[d]['deploy']),cases=sum(v['selector'].startswith('case/')for v in policy[d]['deploy'])))
        result[d]=dict(stats)
    return result
def update(a,stage,block,previous,r,where):
    from lmcore import now
    from schoollm import save
    where.mkdir(parents=True,exist_ok=False)
    r.net.eval()
    first=now()
    rows,data=variables(block)
    init=shadow(r,data)
    scored=now();values=proxy(data,init)
    batches,selected,info=choices(a,stage,rows,values,previous)
    print('before',stage,len(rows),len(batches),init['padded'],round(scored-first,2),flush=True)
    last=now()
    trace=t.learn(r,data,batches,a)
    r.net.eval()
    trained=now();t.check(a,data,batches,trace)
    net=save(r,where/'adapter.safetensors')
    print('trained',stage,net[:14],round(trained-last,2),trace[0]['loss'],trace[-1]['loss'],flush=True)
    middle=now();adjusted=shadow(r,data)
    end=now()
    assert init['padded']==adjusted['padded']
    post=proxy(data,adjusted)
    current=calibrate(block,post)
    doc=dict(stage=stage,pre=put(where/'pre.json',init),post=put(where/'post.json',adjusted),data=hx(block),
        previous=hx(previous),policy=put(where/'list.json',current),net=net,
        trace=put(where/'trace.json',trace),selected=put(where/'selected.json',selected),tables=hx(info),
        before=describe(block,values,previous),interim=describe(block,post,previous),after=describe(block,post,current),
        time=dict(score=scored-first+end-middle,train=trained-last,total=now()-first))
    print('stage',stage,len(batches),[doc['after'][d]['slots']for d in DS],round(doc['time']['total'],2),flush=True)
    return current,put(where/'receipt.json',doc)
def init_reader(a,fileset,label):
    import torch
    from lmcore import make_run
    from schoollm import loadweights
    torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
    dest=make_run(label,a,fileset)
    r=t.actor(a.m,dest,a.seed,a.lr)
    weights,proof=start(a)
    loadweights(r,weights)
    return dest,r,proof
def run(*args):
    import torch
    from lmcore import now
    from schoollm import verify
    parser.prepare();a=config(*args)
    job=os.environ['SLURM_JOB_ID'];tic=now()
    initial=base(a);lock=sha(mesh(a))
    targets=pins(a.m)
    dest,r,proof=init_reader(a,files(a.m),tag(a))
    steps=[];program=initial
    for stage in range(1,7):
        block=block_at(a,stage)
        if stage==1:
            samples=list(variables(block)[1].values())
            check=verify(r,samples)
            print('begin',lock[:12],proof[:12],check,round(now()-tic,1),flush=True)
        program,doc=update(a,stage,block,program,r,dest/str(stage))
        steps.append(doc)
    assert lock==sha(mesh(a)) and targets==pins(a.m)
    print('done',put(dest/'complete.json',dict(job=job,pins=targets,steps=steps,source=proof,initial=hx(initial),
                    lock=lock,verify=check,seconds=now()-tic,memory=torch.cuda.max_memory_allocated()/2**20)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

"""Free command generation at every decision. A second process replays every trajectory."""
import sqlite3,os,sys,time,json,itertools,collections
import adapt887 as fit
import check536 as validation
from adapt887 import ROOT,Path,hx,load,put,sha,cfg,DOM,ORDERS,ARMS,actor,render,env,training
from seal511 import FixedSize
from record531 import read as archive
from read536 import literal
OUT=ROOT/'results/program/888'
VIEWS=render.VIEWS
def views(s,modes):
    assert s in DOM and len(set(modes))==len(modes)>0 and all(h in VIEWS for h in modes)
    return modes
def folder(a,s,modes,j):return ROOT/'runs'/('_'.join(('interactive888',a.m,a.o,a.v,s,views(s,modes),j)))
def dest(a,s,modes):return OUT/a.m/a.o/a.v/s/views(s,modes)
def inputs(a,s):
    wt,h,q=fit.access(a)
    base=fit.signature(a)[0]['files'].copy()
    for f in (Path(__file__).resolve(),fit.dest(a)/'checked.json'):
        base[str(f.relative_to(ROOT))]=sha(f)
    sig=dict(files=base,wt=h,check=q,simulator=env.pins(DOM[s],a.m))
    return sig,wt
def collect(world,block,system,tr,mode,call):
    domain=world.d
    stage=world.start(block)
    n=len(block);assert len(stage)==n and all(not x['end']for _,x in stage)
    qs=[q for q,_ in stage];views=[x for _,x in stage]
    logs=[[]for _ in stage];seen=[[]for _ in stage]
    for t in range(env.LIMIT[domain]):
        batch={};audit={}
        for i,x in enumerate(views):
            if x['end']:continue
            assert len(logs[i])==t==len(seen[i])
            args,info=system.request(tr,qs[i],x,seen[i])
            q=render.show(*args,mode)
            batch[i]=q,env.limit(domain,x)
            ids=info['ids']if mode in 'RL'else[]
            audit[i]=dict(before=hx(x),features=info,examples=ids,rule=None)
        if not batch:break
        responses=call(batch,t)
        assert set(batch)==set(responses)
        commands={i:literal(domain,views[i],responses[i][1])for i in sorted(batch)}
        after=world.step(dict(enumerate(views)),commands)
        assert set(after)==set(commands)
        for i,c in commands.items():
            x=views[i];y=after[i]
            if domain=='shop':assert y['score']==0 or y['end']and c=='click[buy now]'
            entry=audit[i]
            rec,text=responses[i]
            assert rec['tokens']+env.limit(domain,x)<=3950
            hit=entry['features']['hit']
            entry.update(reader=rec,cmd=c,legal=int(env.legal(domain,qs[i],x,seen[i],c)),
                same=int(x['obs']==y['obs']and x['menu']==y['menu']),after=hx(y),
                native=len(y['info']['actions'])if domain=='grid'else 1,
                match=int(hit is not None and hit['action']==c))
            seen[i].append(dict(obs=x['obs'],menu=x['menu'],cmd=c))
            logs[i].append(entry);views[i]=y
    world.finish();output=[]
    for i,k in enumerate(block):
        y=views[i];trace=logs[i]
        assert 1<=len(trace)<=env.LIMIT[domain]and (y['end']or len(trace)==env.LIMIT[domain])
        win=int(y['score']==1 if domain=='shop'else y['score']>0)
        output.append(dict(case=hx(k),mission=hx(qs[i]),first=hx(stage[i][1]),path=trace,score=y['score'],win=win,end=y['end']))
    return output
def measure(domain,k,y,v,membership):
    z=y['path'];raw=validation.measure(domain,k,y,'M'if v in 'RL'else'P',membership)
    assert raw['steps']==raw['calls']and not raw['automated']
    assert raw['examples']==2*raw['steps']*(v in 'RL')
    can=sum(r['features']['hit']is not None for r in z);matched=sum(r['match']for r in z)
    assert 0<=matched<=can<=len(z)
    raw.update(mode=v,potential=can,agree=matched,hints=can*int(v in 'FL'),followed=matched*int(v in 'FL'),
               reduced=sum(r['features']['cap']<900 for r in z),attempts=len(z))
    return raw
def origin(a,s,modes,j,sig):
    p=folder(a,s,modes,j);z=load(p/'sealed.json')
    assert z['args']==vars(a)and z['domain']==s and z['modes']==modes and z['job']==j and z['sig']==sig
    assert z['code']==sha(p/'source.tar.gz')and z['env']==sha(p/'environment.json')and z['device']==fit.platform(p,a)
    assert z['rollouts']==sha(p/'paths.jsonl')
    return p,z
def access(a,s,modes,sig=None):
    if sig is None:sig=inputs(a,s)[0]
    p=dest(a,s,modes);z=load(p/'checked.json')
    d,r=origin(a,s,modes,z['gpu'],sig)
    assert z['data']==sha(p/'episodes.csv')and z['original']==sha(d/'sealed.json')
    return p/'episodes.csv',z,sha(p/'checked.json')
def run(m,o,v,s,modes,j=None):
    a=cfg(m,o,v);domain=DOM[s];views(s,modes)
    t=time.monotonic();job=os.environ['SLURM_JOB_ID'];feed=j is None
    sig,wt=inputs(a,s)
    if feed:
        import torch
        j=job;p=folder(a,s,modes,j);p.mkdir(exist_ok=False,parents=True)
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        source=fit.snapshot(p,sig);r=actor(m,p,a.seed,a.lr);fit.restore(r,wt)
        generate=env.modelcall(r);tr=r.tok;device=fit.platform(p,a)
    else:
        p,original=origin(a,s,modes,j,sig)
        tr=FixedSize(training.tokenizer(m))
    system=render.Aids(domain);first={};counts=collections.Counter();table=[]
    prev=archive(domain)
    old={e['case']for e in prev}
    assert len(old)==len(prev)
    membership={hx(e['goal'])for e in prev},{hx(e['goal'])for e in system.bank}
    with env.environment(domain)as(world,keys),(p/'paths.jsonl').open('x'if feed else'r')as f:
        assert len(set(keys))==len(keys)and not old&set(map(hx,keys))
        for mode in modes:
            for offset,block in env.slices(keys,domain):
                if not feed:
                    records=[]
                    for k in block:
                        w,case=json.loads(next(f))
                        assert w==mode and hx(k)==case['case']
                        records.append(case)
                    generate=validation.recorded(tr,records)
                rebuilt=collect(world,block,system,tr,mode,generate)
                if not feed:assert hx(rebuilt)==hx(records)
                for k,y in zip(block,rebuilt,strict=True):
                    state=y['mission'],y['first']
                    assert first.setdefault(k,state)==state
                    counts.update(episodes=1,commands=len(y['path']),ended=int(y['end']))
                    if feed:print(json.dumps([mode,y],ensure_ascii=False,allow_nan=False,separators=(',',':')),file=f)
                    else:table.append(measure(domain,k,y,mode,membership))
                if feed:f.flush()
                print('acted'if feed else 'replayed',m,o,v,s,mode,offset,counts['episodes'],counts['commands'],round(time.monotonic()-t,2),flush=True)
        if not feed:assert not f.read().strip()
    if domain=='shop':
        assert world.w.summary['n']==counts['episodes']and world.w.summary['actions']==counts['commands']
        assert world.w.summary.get('settled',0)==counts['ended']
    assert counts['episodes']==len(keys)*len(modes)and len(first)==len(keys)
    frame=hx([[hx(k),*first[k]]for k in keys])
    assert sig==inputs(a,s)[0]
    if feed:
        print('sealed',put(p/'sealed.json',dict(job=j,args=vars(a),domain=s,modes=modes,sig=sig,code=source,
            env=sha(p/'environment.json'),device=device,rollouts=sha(p/'paths.jsonl'),frame=frame,counts=dict(counts),
            seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())),flush=True)
    else:
        tr.check()
        assert frame==original['frame']and dict(counts)==original['counts']and len(table)==counts['episodes']
        out=dest(a,s,modes);out.mkdir(parents=True,exist_ok=False)
        tag=put(out/'checked.json',dict(gpu=j,cpu=job,frame=frame,original=sha(p/'sealed.json'),
                 data=validation.save(out/'episodes.csv',table)))
        assert tag==access(a,s,modes,sig)[2]
        print('verified',m,o,v,s,modes,tag,flush=True)
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])

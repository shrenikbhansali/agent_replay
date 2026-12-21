"""Run a closed sequence of deployed snapshots or verify a sealed sequence in fresh games."""
import sqlite3,os,sys,time,collections,tarfile,contextlib
import deploy558 as deploy
from deploy558 import NS,ROOT,Path,sha,hx,put,load,t,parser,flow,core,grow,DS,src,up,json
from seal511 import FixedSize
import check536 as validation
OUT=ROOT/'results/program/558'
def config(m,draw,order,w,wjob,h,hjob,mode,points):
    assert m in (*t.NAMES,'fixed')and order in ('I','B','R')
    assert draw.isdecimal()and wjob.isdecimal()and hjob.isdecimal()
    assert w in ('-',*'UEGNWA')and h in ('-',*'UEGNWA')
    assert len(points)%3==0 and points and all(x in '0123456'for x in points)
    seq=[points[j:j+3]for j in range(0,len(points),3)]
    assert len(set(seq))==len(seq)and len(seq)<=7
    if m=='fixed':assert mode in ('T','X')and points=='000'and w==h=='-'and wjob==hjob=='0'
    else:
        assert mode in ('D','P','Z','C','L','S','H','Q')
        assert w!='-'or all(p[0]=='0'for p in seq)
        assert h!='-'or all(p[1]=='0'for p in seq)
        assert all(p[1]!='0'for p in seq)or mode in ('D','P','Z','S','H')
    return NS(m=m,draw=draw,order=order,w=w,wjob=wjob,h=h,hjob=hjob,mode=mode,points=points,seq=seq,seed=10558+int(draw))
def sections(a):return DS if a.mode!='X'else('shop',)
def tag(a):return '_'.join(['panel558',a.m,a.draw,a.order,a.w+a.h+a.mode,a.points])
def loc(a,job):return ROOT/'runs'/(tag(a)+'_'+job)
def dest(a):return OUT/a.m/('bank'+a.draw)/a.order/(a.w+a.h+a.mode)/a.points
def pins(m):
    sig=deploy.pins(m)
    sig['files'][str(Path(__file__).resolve().relative_to(ROOT))]=sha(Path(__file__))
    return sig
def snapshot(d,sig):
    # A single archive per job avoids many tiny files on the shared filesystem.
    path=d/'source.tar.gz'
    with tarfile.open(path,'x:gz',compresslevel=2)as f:
        for k,v in sig['files'].items():
            assert sha(ROOT/k)==v
            f.add(ROOT/k,arcname=k,recursive=False)
    return sha(path)
def charge(rows):
    z=collections.Counter()
    for x in rows:
        r=x['path']
        z.update(dict(n=1,ended=int(x['end']),decisions=len(r),calls=sum(v['reader']is not None for v in r)))
    return dict(z)
def reference(d,a,job):
    cert=load(d/'complete.json')
    assert cert['job']==job and cert['pins']==pins(a.m)
    assert load(d/'args.json')==vars(a)and sha(d/'source.tar.gz')==cert['code']
    assert cert['file']==sha(d/'games.jsonl')
    if a.m!='fixed':
        env=load(d/'environment.json')
        assert env['seed']==a.seed and env['model']==load(ROOT/'env'/(a.m+'.json'))and env['target']=='full'and env['rank']==8
    return cert
def run(*args):
    parser.prepare();a=config(*args)
    start=time.monotonic();job=os.environ['SLURM_JOB_ID']
    d=loc(a,job);d.mkdir(parents=True,exist_ok=False)
    sig=pins(a.m);archive=snapshot(d,sig);put(d/'args.json',vars(a))
    r=None;tr=None;call=None
    if a.m!='fixed':
        import torch
        from schoollm import loadweights
        torch.set_num_threads(1);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(a.m,d,a.seed,.00005);tr=r.tok
        r.net.eval();call=core.modelcall(r)
    counts={};receipts={};times={}
    out=d/'games.jsonl'
    with out.open('x')as f:
        for domain in sections(a):
            keys=src.frame.requests(domain,'probe');tot=collections.Counter();orig={}
            with src.live(domain,keys)as env:
                for p in a.seq:
                    tic=time.monotonic();label=domain+p
                    wp,q,pin=deploy.preset(a,*map(int,p),domain,r)
                    if wp is not None:loadweights(r,wp)
                    receipts[label]=pin;sub=collections.Counter()
                    for offset,block in core.slices(keys,domain):
                        rows=deploy.verified_batch(a,q,env,block,tr,call)
                        for k,x in zip(block,rows):
                            assert x['case']==hx(k)
                            assert orig.setdefault(k,(x['mission'],x['first']))==(x['mission'],x['first'])
                            print(json.dumps([domain,p,x],ensure_ascii=False,separators=(',',':'),allow_nan=False),file=f)
                        sub.update(charge(rows));f.flush()
                        print('played',label,offset+len(block),round(time.monotonic()-start,1),flush=True)
                    assert sub['n']==len(keys)==len(orig)
                    times[label]=time.monotonic()-tic
                    counts[label]=dict(sub);tot.update(sub)
            src.finished(domain,env,tot['n'],tot['decisions'],tot['ended'])
    assert sig==pins(a.m)
    print('sealed',put(d/'complete.json',dict(pins=sig,job=job,code=archive,sources=receipts,charge=counts,
                     file=sha(out),timing=times,total=time.monotonic()-start)))
from functools import lru_cache
@lru_cache(maxsize=3)
def init_seen(domain):
    return {hx(g['goal'])for g in t.read(domain)}
def evaluate(q,a,domain,p,k,x):
    # Overlap is defined against initialization. Per-stage overlap is reconstructed separately.
    prior=deploy.teachers(domain)[0]
    seen={hx(g['goal'])for g in prior}
    known=init_seen(domain)
    mode='H'if q is not None else a.mode
    stats=validation.measure(domain,k,x,mode,(known,seen))
    r=x['path'];selectors=[];count=0;cases=0;look=0
    if q is not None:
        for v in r:
            if v['rule']is not None:
                name=q.rules[v['rule']]['selector'];selectors.append(name)
                assert name.startswith('case/')==v['access']['fired']
            z=v['access'];cases+=int(z['fired'])
            if z['neighbors']:count+=len(z['neighbors']);look+=1
        assert stats['calls']+len(selectors)==stats['steps']
    return dict(domain=domain,stamp=p,**stats,reads=count,lookups=look,case_actions=cases,
                explicit=len(selectors)-cases,ops=len(set(selectors)),rules=0 if q is None else len(q.rules))
def grade(job,*args):
    parser.prepare();a=config(*args)
    start=time.monotonic();root=loc(a,job);doc=reference(root,a,job)
    tr=None if a.m=='fixed'else FixedSize(t.tokenizer(a.m))
    episodes=[];sigs={};sources={};charges={}
    with (root/'games.jsonl').open()as f:
        for domain in sections(a):
            keys=src.frame.requests(domain,'probe')
            assert set(map(hx,keys)).isdisjoint(set(deploy.teachers(domain)[1])|set(flow.index(deploy.teachers(domain)[0])))
            tot=collections.Counter();orig={}
            with src.live(domain,keys)as env:
                for p in a.seq:
                    label=domain+p
                    wp,q,sources[label]=deploy.preset(a,*map(int,p),domain,None,validate=True)
                    sub=collections.Counter()
                    for offset,block in core.slices(keys,domain):
                        held=[]
                        for k in block:
                            d,u,x=json.loads(next(f))
                            assert d==domain and u==p and x['case']==hx(k)
                            key=[x['case'],x['mission'],x['first']]
                            assert orig.setdefault(k,key)==key
                            held.append(x)
                        call=validation.recorded(tr,held)if tr is not None else None
                        retraced=deploy.verified_batch(a,q,env,block,tr,call)
                        assert len(retraced)==len(held)and hx(held)==hx(retraced)
                        episodes.extend(evaluate(q,a,domain,p,k,x)for k,x in zip(block,retraced))
                        sub.update(charge(retraced))
                    assert sub['n']==len(keys)==len(orig)
                    print('verified',label,len(keys),round(time.monotonic()-start,1),flush=True)
                    charges[label]=dict(sub);tot.update(sub)
            src.finished(domain,env,tot['n'],tot['decisions'],tot['ended'])
            sigs[domain]=hx([orig[k]for k in keys])
        assert not f.read().strip()
    assert charges==doc['charge']and sources==doc['sources']
    if tr is not None:tr.check()
    leaf=dest(a);leaf.mkdir(parents=True,exist_ok=False)
    print('verified',put(leaf/'graded.json',dict(job=job,verify=os.environ['SLURM_JOB_ID'],config=vars(a),
        source=sha(root/'complete.json'),frames=sigs,n=len(episodes),file=validation.save(leaf/'episodes.csv',episodes),
        time=time.monotonic()-start)))
if __name__=='__main__':
    os.umask(0o077);{'play':run,'grade':grade}[sys.argv[1]](*sys.argv[2:])

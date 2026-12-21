"""Play exactly one fresh learning block, closing one prior update except at the shared start."""
import sqlite3,sys,os,collections,time,contextlib
import deploy558 as live
import panel558 as panel
from deploy558 import up,flow,src,DS,t,parser,ROOT,Path,load,sha,put,hx,core,json,c
DOC=ROOT/'notes/560_pre.md'
OUT=ROOT/'results/program/560'
BASE=c.describe
def guard(d,q,obs,menu,past):
    if d=='shop':
        tags=menu['clickables']
        if not menu['has_search_bar']and 'buy now'not in tags and len([k for k in tags if k not in core.shop.NAV])>10:
            return set(),{},[]
    return BASE(d,q,obs,menu,past)
def prepare():
    parser.prepare()
    c.describe=guard
def config(m,draw,order,initial,arm,stage,parent):
    assert arm in ('S','U','G','E','N','M','F','K')
    a=up.config(m,draw,order,arm if arm in ('U','G','E','N')else'U',initial)
    a.stage=int(stage);a.parent=parent;a.arm=arm
    assert str(a.stage)==stage and parent.isdecimal()and 0<=a.stage<=6
    assert (a.stage==0)==(arm=='S')==(parent=='0')
    if arm=='F':assert a.stage<6
    return a
def label(a):
    return '_'.join(['own560',a.m,a.draw,a.order,a.arm,str(a.stage)])
def directory(a,job):return ROOT/'runs'/(label(a)+'_'+job)
def branch(a,job):return OUT/a.m/('bank'+a.draw)/a.order/a.arm/str(a.stage)/job
def pins(a):
    v=panel.pins(a.m)
    for f in (DOC,Path(__file__)):
        v['files'][str(f.resolve().relative_to(ROOT))]=sha(f)
    return v
def prior_args(a):
    assert a.stage>0
    prior='S'if a.stage==1 else a.arm
    p=OUT/a.m/('bank'+a.draw)/a.order/prior/str(a.stage-1)/a.parent/'closed.json'
    m=load(p);key=m['args']
    b=config(a.m,a.draw,a.order,a.initial,prior,str(a.stage-1),key['parent'])
    assert vars(b)==key and p==branch(b,a.parent)/'closed.json'
    return b
def unlock(a,job):
    f=branch(a,job);q=directory(a,job)
    cert=f/'closed.json';meta=load(cert)
    assert meta['job']==job and meta['args']==vars(a)
    assert meta['grading']==sha(ROOT/'src/owncheck561.py')and meta['report']==sha(q/'complete.json')
    assert load(q/'complete.json')['pins']==pins(a)
    return f,q,meta,sha(cert)
def item(f,meta,stem):
    loc=f/(stem+'.json')
    assert meta['files'][stem]==sha(loc)
    return load(loc)
def first():
    lists={};store={}
    for d in DS:
        rows,op=flow.warm(d)
        lists[d]=dict(deploy=op,H=op,default=True)
        store[d]=rows[-flow.SIZE:]
    return lists,store
def install(a,job):
    f,q,meta,proof=unlock(a,job)
    if a.arm in ('S','F','M'):path,_=up.start(a)
    else:path=q/'update/adapter.safetensors'
    assert meta['net']==sha(path)
    rules=item(f,meta,'program');mem=item(f,meta,'active')
    return path,rules,mem,proof
def state(a):
    if not a.stage:
        path,pin=up.start(a);rules,mem=first()
        return path,rules,mem,mem,None,pin
    b=prior_args(a)
    path,rules,old,proof=install(b,a.parent)
    f,q,meta,lock=unlock(b,a.parent)
    assert lock==proof
    played=load(q/'complete.json')
    assert played['n']==400 and played['release']==a.stage
    mem=item(f,meta,'future')
    block=None if a.arm=='F'else item(f,meta,'packet')
    if block is not None:
        for d,z in block.items():
            assert z['info']['final']==hx(mem[d])
            if a.arm!='K':assert z['info']['initial']==hx(old[d])
    if a.arm in ('K','F'):mem=old
    return path,rules,old,mem,block,proof
def update(a,block,previous,r,d):
    if a.arm in ('F','S'):return previous,hx(previous)
    if a.arm=='M':
        _,data=up.variables(block)
        score=up.shadow(r,data)
        adapted=up.calibrate(block,up.proxy(data,score))
        stamp=put(d/'calibration.json',score)
        return adapted,hx([stamp,hx(adapted)])
    fresh,digest=up.update(a,a.stage,block,previous,r,d/'update')
    return (previous if a.arm=='K'else fresh),digest
def actions(d,rules,mem,verify=False):
    return live.Route(d,rules[d],mem[d],'D',verify)
def run(*args):
    prepare();a=config(*args);job=os.environ['SLURM_JOB_ID']
    import torch
    from lmcore import now
    from schoollm import loadweights
    torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
    start=now()
    weights,old,memory,mem,block,previous=state(a)
    path=directory(a,job);path.mkdir(exist_ok=False,parents=True)
    sig=pins(a);archive=panel.snapshot(path,sig);put(path/'args.json',vars(a))
    r=t.actor(a.m,path,a.seed,a.lr)
    loadweights(r,weights);r.net.eval()
    t0=now();program,proof=update(a,block,old,r,path);r.net.eval();t1=now()
    count=0;log={};call=core.modelcall(r);stamp=path/'choices.jsonl'
    print('installed',a.arm,a.stage,round(t1-t0,1),hx(program)[:10],flush=True)
    with stamp.open('x')as f:
        for d in DS if a.stage<6 else ():
            begin=now();keys=src.frame.requests(d,a.order,a.stage+1)
            router=actions(d,program,mem)
            assert not set(map(hx,keys))&set(flow.memory_keys(mem[d]))
            total=collections.Counter()
            with src.live(d,keys)as env:
                for off,group in core.slices(keys,d):
                    rows=router.execute(env,group,r.tok,call)
                    for k,x in zip(group,rows):
                        assert x['case']==hx(k)
                        print(json.dumps([d,x],ensure_ascii=False,allow_nan=False,separators=(',',':')),file=f)
                    f.flush();total.update(panel.charge(rows))
                    print('played',d,off+len(group),round(now()-begin,2),flush=True)
            src.finished(d,env,total['n'],total['decisions'],total['ended'])
            assert total['n']==len(keys)
            log[d]=dict(total=total,order=hx(keys),seconds=now()-begin)
            count+=total['n']
    assert count==(400 if a.stage<6 else 0)and sig==pins(a)
    print('sealed',put(path/'complete.json',dict(job=job,pins=sig,code=archive,previous=previous,before=sha(weights),
           update=proof,active=hx(mem),policy=hx(program),actions=sha(stamp),n=count,release=a.stage+1 if count else None,
           log=log,seconds=now()-start,adapt=t1-t0,memory=torch.cuda.max_memory_allocated()/2**20)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

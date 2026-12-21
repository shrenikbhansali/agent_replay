"""Use unmodified panel rollout and verification with an explicit source of frozen snapshots."""
import sqlite3,os,sys,importlib.util,functools,types
import spend567 as spend
import own560 as own
from own560 import up,flow,t,ROOT,Path,load,put,sha,hx,src,DS
from own560 import live as deploy,panel as original
DOC=ROOT/'notes/568_pre.md'
OUT=ROOT/'results/program/568'
def config(protocol,m,draw,order,w,wjob,h,hjob,mode,points):
    assert protocol in ('own','spend')
    ok='UGENKM'if protocol=='own'else'VJ'
    assert w in tuple(ok)and h in tuple(ok)
    assert m in t.NAMES and (w==h)==(wjob==hjob)
    if protocol=='spend':assert mode in ('D','P','H','Z','S')
    x=original.config(m,draw,order,'U',wjob,'U',hjob,mode,points)
    x.w=w;x.h=h;x.protocol=protocol
    return x
def tag(a):return '_'.join(['field568',a.protocol,a.m,a.draw,a.order,a.w+a.h+a.mode,a.points])
def dest(a):return OUT/a.protocol/a.m/('bank'+a.draw)/a.order/(a.w+a.h+a.mode)/a.points
def pins(m):
    sig=original.pins(m)
    for f in (DOC,Path(__file__),own.DOC,Path(own.__file__),ROOT/'src/owncheck561.py',spend.DOC,Path(spend.__file__)):
        sig['files'][str(f.resolve().relative_to(ROOT))]=sha(f)
    return sig
@functools.lru_cache(None)
def history(m,draw,order,arm,job):
    srcpath=own.OUT/m/('bank'+draw)/order/arm/'6'/job/'closed.json'
    cmd=load(srcpath)['args']
    last=own.config(m,draw,order,cmd['initial'],arm,'6',cmd['parent'])
    out={};a=last
    for i in range(6,-1,-1):
        assert a.stage==i and a.arm==('S'if i==0 else arm)
        f,q,z,pin=own.unlock(a,job)
        doc=load(q/'complete.json')
        assert doc['n']==(400 if i<6 else 0)
        if i<6:assert doc['release']==i+1
        if i==0:assert doc['previous']==up.start(a)[1]
        if i<6:assert load(own.directory(*out[i+1][:2])/'complete.json')['previous']==pin
        out[i]=(a,job,pin)
        if i:job=a.parent;a=own.prior_args(a)
    return out
@functools.lru_cache(None)
def spend_args(m,draw,order,arm,job):
    where=ROOT/'runs'/('_'.join(['spend567',m,draw,order,arm,job]))
    initial=load(where/'args.json')['initial']
    a=spend.config(m,draw,order,arm,initial)
    assert vars(a)==load(where/'args.json')
    return a
def resolve(a,side):
    v=getattr(a,side);job=getattr(a,side+'job')
    args=(a.m,a.draw,a.order,v,job)
    if a.protocol=='own':return history(*args)[6]
    x=spend_args(*args)
    return x,job,spend.locked(x,job)[1]
def snapshot(a,side,i):
    x,job,proof=resolve(a,side)
    if a.protocol=='own':
        state=history(a.m,a.draw,a.order,x.arm,job)
        b,j,pin=state[i]
        wt,op,mem,receipt=own.install(b,j)
        assert pin==receipt
        return wt,op,mem,pin
    wt,op,receipt=spend.asset(x,job,i)
    assert proof==receipt
    return wt,op,None,proof
def preset(a,w,h,m,d,r,validate=False):
    wp,_,_,wref=snapshot(a,'w',w)
    _,lists,_,href=snapshot(a,'h',h)
    if a.protocol=='spend':
        stash=deploy.mstore(d,a.order,m)
        if m:assert flow.verify_source(a.m,a.draw,a.order)['index'][m-1][d]['final']==hx(stash)
        mref=hx(stash)
    else:
        # Memory, like the list, belongs to the external policy.
        _,_,stores,mref=snapshot(a,'h',m)
        stash=stores[d]
    assert not set(map(hx,src.frame.requests(d,'probe')))&set(flow.memory_keys(stash))
    q=deploy.Route(d,lists[d],stash,a.mode,validate)
    return wp,q,dict(actor=wref,procedure=href,actions=hx(q.rules),memory=q.history,prefix=hx(stash),file=sha(wp),provenance=mref)
@functools.lru_cache(None)
def enrollment(d):
    records,program=flow.warm(d)
    keys=[hx(k)for i in range(1,7)for k in src.frame.requests(d,'I',i)]
    assert len(set(keys))==len(keys)
    return records,dict.fromkeys(keys),program
def module():
    # Use a private copy so that all original model and episode receipts remain verifiable.
    spec=importlib.util.spec_from_file_location('field568_panel',original.__file__)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    obj.config=config;obj.tag=tag;obj.dest=dest;obj.pins=pins;obj.OUT=OUT
    obj.deploy=types.SimpleNamespace(preset=preset,teachers=enrollment,verified_batch=deploy.verified_batch)
    return obj
panel=module()
def start(mode,*args):
    if mode=='grade':job,*args=args
    a=config(*args)
    if a.protocol=='own':own.prepare()
    else:up.parser.prepare()
    for s in ('w','h'):resolve(a,s)
    if mode=='play':panel.run(*args)
    else:
        assert mode=='grade'
        panel.grade(job,*args)
if __name__=='__main__':
    os.umask(0o077);start(*sys.argv[1:])

"""A fixed deployed actor with lazy evaluation and provenance for executable retrieval."""
import sqlite3,os,sys,time,collections,functools,contextlib
import verify557 as check
from verify557 import up
from update556 import flow,parser,grow,DS,c,src,t,ROOT,Path,load,sha,hx,put,NS
from flow555 import core,json,memory
DOC=ROOT/'notes/558_pre.md'
BASIC=core.describe
BASE=core.compiler
def choose(op,style):
    if style=='P':return []
    k=dict(D='deploy',Z='deploy',C='plain',L='L',S='H',H='H',Q='Q')[style]
    rules=[dict(v)for v in op[k]]
    if (style in ('D','Z')and op['default'])or style=='S':
        rules.append(dict(guard='*',selector='case/both/8'))
    if style=='Z':rules=[r for r in rules if not r['selector'].startswith('case/')]
    if style in ('H','Z','C'):assert not any(r['selector'].startswith('case/')for r in rules)
    return rules
class Query(memory.Memory):
    def rank(self,*args):
        self.neighbors=super().rank(*args)
        return self.neighbors
class Route:
    def __init__(self,d,op,mem,style,trace=False):
        self.d=d;self.rules=choose(op,style)
        self.history=hx(flow.memory_keys(mem))
        self.query=Query(d,mem)if any(r['selector'].startswith('case/')for r in self.rules)else None
        self.trace=trace
        self.pending={}
    def describe(self,d,q,x,past):
        assert d==self.d
        return BASIC(d,q,x,past),(q,x['obs'],past)
    def propose(self,rules,observation):
        desc,(q,obs,past)=observation
        tag=id(past)
        assert rules is self.rules and tag not in self.pending
        guards,select,allowed=desc
        enriched=None;retrieved=[];decision=None
        for j,rule in enumerate(rules):
            if rule['guard']not in guards:continue
            name=rule['selector']
            if name.startswith('case/')and enriched is None:
                enriched=grow.extend(self.query,q,obs,past,desc)
                select=enriched[1]
                retrieved=[[int(self.query.rows[i][0]),int(self.query.rows[i][1])]for i in self.query.neighbors]
            if name in select:
                decision=dict(index=j,action=select[name]);assert decision['action']in allowed
                break
        if self.trace:
            allstate=grow.extend(self.query,q,obs,past,desc)if self.query is not None else desc
            assert decision==c.propose(rules,allstate)
        flag=decision is not None and rules[decision['index']]['selector'].startswith('case/')
        assert not flag or retrieved
        self.pending[tag]=dict(fired=bool(flag),neighbors=retrieved)
        return decision
    def intervene(self,collect):
        def record(i,q,past,x,cmd,y,part):
            trace=self.pending.pop(id(past))
            part['access']=trace
            if collect is not None:
                if trace['fired']:part['memory543']=dict(applied=True)
                collect(i,q,past,x,cmd,y,part)
        return record
    def execute(self,env,keys,tr,call,collect=None):
        assert not self.pending and env.d==self.d
        assert core.compiler is BASE and core.describe is BASIC
        core.compiler=NS(propose=self.propose,describe=BASE.describe,menus=BASE.menus)
        core.describe=self.describe
        try:
            output=core.batch(env,keys,'H',self.rules,None,tr,call,self.intervene(collect))
            assert not self.pending
            return output
        finally:
            core.compiler=BASE
            core.describe=BASIC
@functools.lru_cache(maxsize=3)
def teachers(d):
    prior,program=flow.warm(d)
    return prior,flow.index(src.history(d)),program
@functools.lru_cache(maxsize=32)
def mstore(d,order,stamp):
    # The only records passed to a router belong to the designated prefix.
    assert 0<=stamp<=6
    old,learn,program=teachers(d)
    use=old.copy()
    for i in range(1,stamp+1):
        use.extend(flow.approved([learn[hx(k)]for k in src.frame.requests(d,order,i)]))
    return use[-flow.SIZE:]
def fitargs(a,side):
    v=getattr(a,side);job=getattr(a,side+'job')
    assert v!='-'
    cert=up.OUT/a.m/('bank'+a.draw)/a.order/v/'checked.json'
    assert load(cert)['job']==job
    raw=ROOT/'runs'/('_'.join(['update556',a.m,a.draw,a.order,v,job]))
    origin=load(raw/'args.json')['initial']
    return up.config(a.m,a.draw,a.order,v,origin),job
def snapshot(a,side,stage):
    if getattr(a,side)=='-':
        assert stage==0
        args=up.config(a.m,a.draw,a.order,'U',getattr(a,side+'job'))
        wt,pin=up.start(args)
        return wt,{d:dict(deploy=flow.warm(d)[1],H=flow.warm(d)[1],default=True)for d in DS},pin
    return check.asset(*fitargs(a,side),stage)
def preset(a,w,h,m,d,r,validate=False):
    if a.m=='fixed':return None,None,dict(policy=a.mode)
    wp,_,wref=snapshot(a,'w',w)
    _,lists,href=snapshot(a,'h',h)
    op=lists[d]
    stash=mstore(d,a.order,m)
    if m:
        seq=flow.verify_source(a.m,a.draw,a.order)
        assert seq['index'][m-1][d]['final']==hx(stash)
    q=Route(d,op,stash,a.mode,validate)
    return wp,q,dict(actor=wref,procedure=href,actions=hx(q.rules),memory=q.history,prefix=hx(stash),file=sha(wp))
def pins(m):
    parser.prepare()
    main=m if m!='fixed'else'olmo7'
    paths=[DOC,Path(__file__),check.DOC,Path(check.__file__),ROOT/'src/check536.py',ROOT/'src/seal511.py',*up.files(main)]
    return dict(files={str(p.relative_to(ROOT)):sha(p)for p in paths},
                env={d:core.pins(d,main)['env']for d in DS})
def verified_batch(a,q,env,keys,tr,call):
    if a.m=='fixed':return core.batch(env,keys,a.mode,[],None,None,None)
    return q.execute(env,keys,tr,call)

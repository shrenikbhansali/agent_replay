"""Translate each archived index to a frozen collection of blind deployment prompts."""
import sqlite3,os,sys,time,itertools,collections,functools
import hold811 as plan
import quality808 as controls
from hold811 import ROOT,Path,hx,sha,put,load,orig,old,t,panel,gen,PAIRS,RULES
from quality808 import design,base,AGENTS,FITS
OUT=ROOT/'results/program/812'
POLICIES=PAIRS+AGENTS
def config(m,p):
    assert m in ('olmo1','olmo7')and p in POLICIES
    a=orig.config(m,'0',p if p in PAIRS else p[0]);a.agent=p
    return a
def loc(m):return OUT/(m+'.json')
def pins(m):
    sig=design.pins(m)
    other=plan.pins()
    for k,v in other['files'].items():assert sig['files'].setdefault(k,v)==v
    for f in (Path(__file__),Path(controls.__file__),Path(design.__file__),Path(plan.__file__),
              plan.OUT/'ranks.json',plan.OUT/'sealed.json',design.loc(m)):
        sig['files'][str(f.resolve().relative_to(ROOT))]=sha(f)
    return sig
def family(p):
    assert p in POLICIES
    return p[1]if p in PAIRS else ('named'if p[0]=='L'else'plain')
def plans(g):
    return tuple(x for x in PAIRS if g in ('named','plain')or x[1]==g)
def views(g):
    return ['D']+[s+v for s in ('RL'if g=='named'else'R')for v in RULES]
def questions(g):
    mem,asks=plan.available()
    choices,z,digest=plan.read()
    msgs={};routes={}
    for p in plans(g):
        bank={k:mem[k]for k in z['policies'][p]['ids']}
        assert len(bank)==64
        for k,q in sorted(asks.items()):
            path={}
            for v in views(g):
                a=choices[p][v[-1]][k]if v!='D'else None
                demos=[bank[i]for i in a['keys']]if a else []
                roster=old.state(3)[0]if v[0]=='L'else []
                s=old.message(q,roster,demos);h=hx(s)
                assert msgs.setdefault(h,s)==s
                path[v]=h
                if v=='D':assert s==orig.message(3,q,'D')
            routes[p+'|'+k]=path
    assert len(routes)==800*len(plans(g))and len(msgs)>=1600
    assert len({x['D']for x in routes.values()})==800
    return msgs,routes
def summary(msgs,routes,width):
    return dict(distinct=len(msgs),n=len(routes),data=hx(msgs),index=hx(routes),inputs=sum(width[k]for k in msgs),
                maxin=max(width[k]for k in msgs))
def verify(m):
    tr=panel.FixedSize(t.tokenizer(m));sig=pins(m);tic=time.monotonic()
    mem,asks=plan.available();_,params,trace=plan.read()
    fees={}
    for p in PAIRS:
        lines=['Previous request: '+mem[k]['q']+'\nCall: '+orig.call(mem[k])for k in params['policies'][p]['ids']]
        fees[p]=dict(payload_bytes=sum(len(v.encode())for v in lines),tokens=sum(len(tr.encode(v,add_special_tokens=False))for v in lines))
    costs={};widths={}
    for g in sorted(set(map(family,POLICIES))):
        msgs,routes=questions(g)
        for k,v in msgs.items():
            if k not in widths:widths[k]=len(gen.prepare(tr,v))
        costs[g]=z=summary(msgs,routes,widths)
        assert z['maxin']+160<=3950
        print(m,g,z['distinct'],z['n'],z['inputs'],z['maxin'],round(time.monotonic()-tic,2),flush=True)
    tr.check()
    assert sig==pins(m)
    print('verified',put(loc(m),dict(job=os.environ['SLURM_JOB_ID'],sig=sig,policy=trace,fees=fees,stats=costs)))
if __name__=='__main__':
    os.umask(0o077)
    for model in sys.argv[1:]:verify(model)

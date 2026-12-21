"""Hold training messages and row weights fixed, change supervision by answer position."""
import sqlite3,sys,os,functools,collections,itertools,math
import branch759 as base
from branch759 import ROOT,Path,hx,sha,put,load,src,t,gen,panel,frozen,origin,start,questions,VIEWS
OUT=ROOT/'results/program/773'
DOC=ROOT/'notes/773_pre.md'
ARMS=('B','M','A','U','V')
def config(m,v):
    assert v in ARMS
    a=base.config(m,'B');a.policy=v
    return a
def path(m):return OUT/(m+'.json')
def pins(m):
    z=base.pins(m)
    assert load(base.path(m))['pins']==z
    for p in (Path(__file__),DOC,Path(base.__file__),base.path(m)):
        z['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return z
def plan(k,m,n,new,helped,arm):
    assert 0<m<n and arm in ARMS
    names=set(range(m))
    idx=sorted(range(n),key=lambda j:hx(['token773',k,j]))[:m]if arm in 'UV'else names
    selected=set(idx);assert len(selected)==m
    d=min(m,n-m);z=0 if new or arm=='B'else (-1 if helped else 1)*(1 if arm in 'MU'else -1)
    w=[1+z*d/m if j in selected else 1-z*d/(n-m) for j in range(n)]
    assert min(w)>=0 and max(w)<=2 and abs(sum(w)-n)<1e-10
    return w
def prepare(tok,i,arm):
    table,steps,budget=base.prepare(tok,i,'B')
    oldrows=base.routing(i)[0];sel=base.schedule(i,'B')[0]
    names=sorted({x['action']for x in oldrows.values()})
    ids=tok(names,add_special_tokens=False).input_ids
    prefix=dict(zip(names,ids,strict=True))
    info={};count=collections.Counter()
    for k,z in itertools.chain.from_iterable(sel):
        u=base.key(k,z)
        if u in info:continue
        x=oldrows[k];y=table[u][2];q=prefix[x['action']]
        new=x['at']==i;got=z is not None
        assert y[:len(q)]==q and len(y)>len(q) and y[-1]==tok.eos_token_id
        w=plan(k,len(q),len(y),new,got,arm)
        # Codes 0..7 distinguish arrival, display and part of the answer.
        offset=4*int(new)+2*int(got)
        g=[offset+int(j>=len(q))for j in range(len(y))]
        info[u]=(w,g)
    assert set(info)==set(table)
    exposures=collections.Counter(itertools.chain.from_iterable(steps))
    totals=[0.]*8;size=[0]*8
    for k,x in oldrows.items():
        a,b=base.key(k,None),base.key(k,k)
        if a not in exposures and b not in exposures:continue
        assert exposures[a]==exposures[b]>0 and table[a][2]==table[b][2]
        assert all(abs(x+y-2)<1e-10 for x,y in zip(info[a][0],info[b][0],strict=True))
        for u in (a,b):
            for w,g in zip(*info[u],strict=True):
                if g>=4:assert w==1
                size[g]+=exposures[u];totals[g]+=w*exposures[u];count['zero']+=exposures[u]*int(w==0)
    assert sum(size)==budget['outputs']and abs(sum(totals)-sum(size))<1e-6
    assert size[0:2]==size[2:4]and size[4:6]==size[6:8]
    return table,steps,dict(**{**budget,'variant':arm},credit=hx(info),n_zero=count['zero'],size=size,mass=totals),info
def validate(m):
    sig=pins(m);root=load(base.path(m))
    tr=panel.FixedSize(t.tokenizer(m));bills={k:[] for k in ARMS}
    for i in (1,2,3):
        actual=root['budgets']['B'][i-1]
        masks={}
        for v in ARMS:
            _,__,b,c=prepare(tr,i,v)
            assert all(actual[k]==b[k]for k in actual if k!='variant')
            bills[v].append(b);masks[v]=c
        for u,(w,g)in masks['B'].items():
            assert set(w)=={1}and all(masks[v][u][1]==g for v in ARMS)
            for x,y in [('M','A'),('U','V')]:
                assert all(abs(a+b-2)<1e-10 for a,b in zip(masks[x][u][0],masks[y][u][0],strict=True))
            assert all(sorted(masks[x][u][0])==sorted(masks[y][u][0])for x,y in [('M','U'),('A','V')])
        print('checked',m,i,actual['outputs'],bills['M'][-1]['n_zero'],bills['A'][-1]['n_zero'],flush=True)
    tr.check();assert pins(m)==sig and not path(m).exists()
    print('verified',put(path(m),dict(model=m,pins=sig,job=os.environ['SLURM_JOB_ID'],history=root['history'],serving=root['serving'],budgets=bills)))
if __name__=='__main__':
    os.umask(0o077);validate(*sys.argv[1:])

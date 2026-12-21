"""Paired order interventions with no additional weight updates or access to grades."""
import sqlite3,os,sys,time,collections,types,functools
import panel558 as panel
from panel558 import NS,ROOT,Path,sha,hx,put,load,t,parser,flow,core,grow,DS,src,up,json,deploy
OUT=ROOT/'results/program/677'
DOC=ROOT/'notes/677_pre.md'
DESIGNS={'DR':(1,0),'DU':(1,1),'DF':(1,2),'OR':(0,0),'OU':(0,1),'OF':(0,2),'PP':(2,0),'CC':(3,0)}
def config(m,order,arm,job,domain,code,phases):
    assert domain in DS and code in DESIGNS and arm in ('U','G')
    assert set(phases)<=set('123456')and len(set(phases))==len(phases)
    h,r=DESIGNS[code]
    points=''.join(v+str(h)+str(r)for v in phases)
    a=panel.config(m,'1',order,arm,job,arm,job,'D',points)
    a.code=code;a.phases=phases;a.domain=domain
    return a
def folder(a,j):return ROOT/'runs'/('_'.join(['recover677',a.m,a.order,a.w,a.domain,a.code,a.phases,j]))
def dest(a):return OUT/a.m/a.order/a.w/a.domain/a.code/a.phases
def pins(m):
    sig=panel.pins(m)
    for p in [DOC,Path(__file__).resolve()]:sig['files'][str(p.relative_to(ROOT))]=sha(p)
    return sig
def priority(d,k):return hx([10677,d,k])
@functools.lru_cache(None)
def sample(d,order,stage):
    old,learn,_=deploy.teachers(d)
    bank=old[-flow.SIZE:]
    assert len(bank)==flow.SIZE==len(flow.index(bank))
    for s in range(1,stage+1):
        for key in src.frame.requests(d,order,s):
            game=learn[hx(key)]
            if game['approved']:
                bank=sorted(bank+[game],key=lambda z:priority(d,z['case']))[:flow.SIZE]
    assert len(bank)==flow.SIZE==len(flow.index(bank))
    return bank
def preset(a,w,h,m,d,r,validate=False):
    assert (h,m)==DESIGNS[a.code]and d==a.domain and str(w)in a.phases
    wp,learned,ref=deploy.snapshot(a,'w',w)
    if h==0:
        _,lists,href=deploy.snapshot(a,'h',0)
    else:lists=learned;href=ref
    style=('D','D','P','C')[h]
    if m==1:
        stash=sample(d,a.order,w)
        if w==6:assert all(hx(stash)==hx(sample(d,o,w))for o in 'IBR')
    elif m==2:stash=deploy.mstore(d,a.order,0)
    else:
        stash=deploy.mstore(d,a.order,w)
        assert flow.verify_source(a.m,a.draw,a.order)['index'][w-1][d]['final']==hx(stash)
    assert len(stash)==flow.SIZE
    q=deploy.Route(d,lists[d],stash,style,validate)
    return wp,q,dict(actor=ref,procedure=href,actions=hx(q.rules),memory=q.history,prefix=hx(stash),
            file=sha(wp),style=style,anchor=h==0,mode=m,capacity=len(stash))
def view(fn,**extras):
    return types.FunctionType(fn.__code__,dict(fn.__globals__,**extras),fn.__name__,fn.__defaults__,fn.__closure__)
reference=view(panel.reference,pins=pins)
def run(mode,*args):
    assert mode in ('play','grade')
    proxy=NS(**dict(vars(deploy),preset=preset))
    body=view(panel.run if mode=='play'else panel.grade,sections=lambda a:(a.domain,),pins=pins,config=config,deploy=proxy,
              loc=folder,dest=dest,reference=reference)
    body(*args)
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

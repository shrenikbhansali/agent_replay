"""Prepare all configurations of the external graph planner without inspecting reference actions."""
import numpy as np
from mms_inputs import (public,fields,question,defs,prepfiles,location,KEYS,AREA,OUT,ROOT,
                    descriptor,pointer,NOTE,ARMS,read,write,sha)
from graph_engine import planner,route_path
from live_data import label
from api_bank import completed
from dataclasses import dataclass
VIEWS=('full','three','short')
POLICIES=('model','lex','mixed','code','both','first','second','portable','store','all')
ADAPT=('model','code','both','store','all')
def source(q):
    if q.source=='static':return None
    a,m=q.source.split('-')
    assert a in ('m','h')and m in ('uniform','draw')and q.which=='human'
    return descriptor(q.model[-1],a,m)
def sender(q):
    agent=source(q)
    return 'static'if agent is None else pointer(agent)
def version(q):return f'mms289_{q.model}_{q.which}_{q.source}_{q.tag}'
def checkpoint(q):
    agent=source(q)
    if agent is None:return None
    d=completed(label(agent));meta=read(d/'done.json')
    p=d/'stage3.json';assert sha(p)==meta['stages'][3]
    x=d/'adapter3'/'adapter_model.safetensors'
    assert sha(x)==read(p)['adapter']
    return x
def inputs(q,view):
    loc=location(q.which,view,sender(q))
    base=prepfiles(view)+[loc.with_suffix('.json'),loc.with_suffix('.npz')]
    return {p.name:sha(p)for p in base}
def modules():
    return [ROOT/'src'/f'{k}.py'for k in ('mms_probe','mms_plan','mms_inputs','mms_cases',
        'graph_engine','graph_public','graph_store','skill_prior','solver_data','graph_tasks','skill_nouns')]+[NOTE,ARMS]
def item_map(q,view):
    agent=source(q)
    x,q0=fields(q.which,view,sender(q))
    if agent is None:
        def extract(m,k='R'):
            p,f=[q0[f'{k}{m}_{a}_off']for a in 'mh']
            return p,f,.5*(p+f)
        p,s,c=extract(q.model)
        other=extract('olmo1'if q.model=='olmo7'else'olmo7')[2]
        mem=extract(q.model,'M')[2]
        pack=dict(lex=q0['LEX'],code=c,first=p,second=s,portable=other,store=mem)
    else:pack=dict(lex=q0['LEX'],code=q0['R'+sender(q)],store=q0['M'+sender(q)])
    return x,pack
def canonical(x,b):
    # Reindex the controlled shortlist into the full-menu scalar cache.
    if x.menu==b.menu:return list(range(len(x.menu)))
    return [x.menu.index(k)for k in b.menu]
def standard(v):
    if len(v)==0:return v
    return (v-v.mean())/max(v.std(),1e-5)
def aggregate(v,d,arm):
    if arm=='lex':return d['lex']
    if arm=='code':return d['code']
    if arm=='model':return v
    if arm=='mixed':return .5*(standard(v)+standard(d['lex']))
    if arm=='all':return v+d['code']+d['store']
    if arm=='both':return v+d['code']
    assert arm in ('first','second','portable','store')
    return v+d[arm]
@dataclass
class MenuPlan:
    position:int
    uid:str
    board:object
    view:str
    arm:str
    reindex:list
    selected:tuple
    slots:list
    def at(self,i,j):return self.position,self.reindex[i],self.reindex[j]
    def asked(self):return [self.at(i,j)for i,j in self.slots]
    def details(self):return [self.uid,self.view,self.arm,list(self.selected)]
def shortlist(q,full,view,bs,pack,nodes):
    assert list(full)==list(bs)
    for index,(u,b)in enumerate(bs.items()):
        order=canonical(full[u],b)
        z=nodes[index,order]
        d={k:v[index,order,order]for k,v in pack.items()}
        menu=planner(b,'node')
        for arm in (POLICIES if q.source=='static'else ADAPT):
            raw=aggregate(z,d,arm)
            assert raw.shape==(len(order),)and np.isfinite(raw).all()
            # Diagonal entry e=(i,i) is candidate i.
            selected=tuple(i for i,j in menu.first(np.diag(raw)))
            need=b.slots(selected,typed=True)
            yield MenuPlan(index,u,b,view,arm,order,selected,need)
def deploy(menu:MenuPlan,edgepack,edges):
    slots=menu.slots
    c=menu.asked()
    raw=np.array([edges[t]for t in c])
    d={k:np.array([v[t]for t in c])for k,v in edgepack.items()}
    scores=aggregate(raw,d,menu.arm)
    assert np.isfinite(scores).all()
    b=menu.board
    x=np.full((len(b.menu),len(b.menu)),np.nan)
    for e,s in zip(slots,scores):x[e]=s
    path=route_path(b,menu.selected,x)
    tree=planner(b,'typed_tree',menu.selected).first(x)
    route=path if path is not None else tree
    def named(r):
        return []if r is None else sorted([[b.menu[i],b.menu[j]]for i,j in r])
    charge=0 if menu.arm in ('code','lex')else 1
    return dict(uid=menu.uid,view=menu.view,arm=menu.arm,names=sorted(b.menu[i]for i in menu.selected),
        path=bool(path is not None),edges=named(route),tree=named(tree),
        names_cost=charge*len(b.menu),links_cost=charge*len(slots),links_available=len(slots))
def union(q,full,nodes,view):
    bs,p=item_map(q,view)
    options=list(shortlist(q,full,view,bs,p,nodes))
    pending=set(t for opt in options if opt.arm not in ('code','lex')for t in opt.asked())
    for opt in options:
        if opt.arm in ('code','lex'):
            # Their link scores use no neural output, including slots absent from the union.
            continue
        assert all(t in pending for t in opt.asked())
    return options,pending,p
def deliver(options,p,results):
    out=[]
    for opt in options:
        cache=results if opt.arm not in ('code','lex')else {v:0. for v in opt.asked()}
        out.append(deploy(opt,p,cache))
    return out
def test():
    from types import SimpleNamespace
    rng=np.random.default_rng(289)
    for a in ('human','raw'):
        q=SimpleNamespace(model='olmo1',which=a,source='static',tag='a')
        full=public(a,'full')
        nodes=rng.normal(size=(len(full),33))
        assert len(full)==791
        for view in VIEWS:
            options,pending,p=union(q,full,nodes,view)
            print(a,view,len(options),len(pending),flush=True)
            result=deliver(options,p,{k:rng.normal()for k in sorted(pending)})
            assert len(result)==len(full)*len(POLICIES)
            for r in result:
                assert len(r['names'])==(3 if view=='three'else full[r['uid']].n)
                assert len(r['edges'])in (0,len(r['names'])-1)
                assert all(i in r['names']and j in r['names']for i,j in r['edges'])
            del options,p
if __name__=='__main__':test()

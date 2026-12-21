"""299. Continual decision program. No answer access. All neural returns use an instrumented per-state cache."""
import numpy as np
from dataclasses import dataclass
from types import SimpleNamespace
from live_data import (sha,read,write,ROOT,OUT,AREACODES,required,boards,approved,blocks,files,codes,markers,
        start,original,pack,unpack,PassBit)
from graph_engine import planner,route_path
from graph_store import alternatives
from joint_agent import State,Meta,MODES
from successor import fit_pair,VIEWS,gather,Spec
from fresh_fit import hashed,transform,radius
from mask_agent import wire_step,menu_sets
from plan_cert import names
from compiled_rules import rulebook

def ingredients():
    return list(dict.fromkeys(codes()+[ROOT/'src'/f'{s}.py'for s in (
        'port_live','port_loop','device_eval','device_policy','budget_prep','joint_agent','joint_fit','mask_agent','refit_cover',
        'fresh_fit','plan_cert','successor','teaching','score_cert','live_grade','mms_probe')]+[ROOT/'notes/299_loop_pre.md']))
def label(q):return f'live299_{q.size}_{q.area}_{q.policy}_{q.cost}_{q.acquire}_{q.seed}_{q.tag}'
def terms(q):
    c,b,rho={
        'light':(.01,.2,.5),'normal':(.05,.2,.5),'severe':(.2,.04,.5),'low':(.05,.04,.5),
        'high':(.20,.2,.5),'free':(0.,.2,.5),'loose':(0.,.5,.5),'actor':(.01,.2,0.)}[q.cost]
    return Spec(gate='fixed',floor=b,charge=c,premium=rho,price=q.price,M=q.memory,R=q.program)
def exposure(q,serve=False):
    if serve and q.teacher:return (0.,'portable')
    if q.policy in ('live','uniform','skip','off','hard'):return (0.,'portable')
    assert q.policy in VIEWS
    return (q.alpha,q.policy)
def phase(q,served=False):
    p=terms(q);a,v=exposure(q,served)
    return dict(p=p,alpha=a,view=v)
def cal_key(mode):return MODES.index(mode)
def unique(keys):return list(dict.fromkeys(keys))
class Scores:
    def __init__(self,oracle,already=None):
        self.values={}if already is None else dict(already)
        self.oracle=oracle
        self.log=[]
    def get(self,keys,reason):
        todo=[k for k in unique(keys)if k not in self.values]
        if todo:
            z=np.asarray(self.oracle(todo,reason),float)
            assert z.shape==(len(todo),)and np.isfinite(z).all()
            self.log.append(dict(keys=todo,reason=reason,values=z))
            assert self.values.keys().isdisjoint(todo)
            self.values.update(zip(todo,z))
        return np.array([self.values[k]for k in keys],float)
    def fetch(self,board,stage,order):
        rows=[(u,e)for u in board for e in order[u]]
        return self.get(rows,stage)
    def save(self,d,prefix):
        z=np.concatenate([x['values']for x in self.log])if self.log else np.zeros(0)
        p=d/(prefix+'.npy');np.save(p,z)
        metadata=[dict(name=x['reason'],keys=[[u,*e]for u,e in x['keys']])for x in self.log]
        assert len(z)==sum(len(x['keys'])for x in metadata)
        return dict(lookup=write(d/(prefix+'.json'),metadata),returns=sha(p),n=len(z))
def prior(table):
    return {(u,e):float(x[e])for u,x in table.items()for e in np.ndindex(x.shape)}
def scaled(group,data,common,margin):
    z={u:np.zeros_like(b.ids,dtype=float)for u,b in group.items()}
    for (u,(i,j)),x in data.items():
        if u in group:z[u][i,j]=x
    out={}
    for u,v in z.items():
        mask=np.eye(len(v),dtype=bool)
        out[u]=np.where(mask,transform(v,common[0]),transform(v,common[1]))
    # Omitted calls have t=0, independently of the calibration center.
    out0={u:np.zeros_like(y)for u,y in out.items()}
    for u,ij in data:
        if u in group:out0[u][ij]=margin[u][ij]*out[u][ij]
    return out0
def serve(group,cheap,bounds,common,cache,limit=4,dense=False):
    # One name batch for the entire four-choice list, then the union of needed wiring calls.
    choices={};left={}
    for u,b in group.items():
        if dense:left[u]=tuple(b.slots())
        else:
            family=names(len(b.menu),b.n)
            left[u]=family.query(cheap[u],bounds[u],0.,limit,cushion=1.e-8)
    cache.fetch(group,'service_names',left)
    x=scaled(group,cache.values,common,bounds)
    right={}
    for u,b in group.items():
        options=planner(b,'node').top(cheap[u]+x[u],limit)
        choices[u]=options
        jobs=set()
        for choice in options:
            ns=tuple(i for i,j in choice)
            tree=planner(b,'typed_tree',ns)
            if dense:jobs.update(tree.entries)
            else:
                p=wire_step(b,choice,cheap[u],bounds[u])
                jobs.update(p.queries)
                if p.law in ('path','long'):
                    jobs.update(menu_sets(tree,cheap[u],bounds[u])[0])
        right[u]=tuple(sorted(jobs))
    cache.fetch(group,'service_links',right)
    x=scaled(group,cache.values,common,bounds)
    result={u:cheap[u]+x[u]for u in group}
    assert all(planner(b,'node').top(result[u],limit)==choices[u]for u,b in group.items())
    return result
def current(q,kernel,cache,mode,served):
    """Use an adverse optimizer for a pair of exposures. Stop only on a simultaneous certificate."""
    f=kernel.f
    C=kernel.coords
    calidx=hashed(C,q.cal)
    sample=cache.get([C[j]for j in calidx],'calibration_'+mode)
    center=(float(sample.mean()),max(.01,float(sample.std())))
    settings=phase(q,served)
    beta=settings['p'].floor
    a=settings['alpha'];pa,pm=VIEWS[settings['view']]
    I,J=f.pos,f.neg
    sign=np.ones(f.sz);sign[I]=-1.
    events=[]
    if q.acquire=='full'or q.policy=='hard':cache.get(C,'full_'+mode)
    start=None
    norm2code=settings['p'].R*np.einsum('ij,ij->i',kernel.A,kernel.A)
    norm2mem=2*settings['p'].M*f.K.diagonal()[f.p.cases]
    for trial in range(7):
        known=np.array([x in cache.values for x in C])
        returned=np.array([cache.values.get(x,0.)for x in C])
        t=np.where(known,transform(returned,center),sign)
        lesson=fit_pair(f,kernel.A,t,**settings,start=start,tol=2.e-12)
        unknown=~(known[I]&known[J])
        h=settings['p'].r+beta*(t[J]-t[I])
        rad=(2*(lesson.stats['gap']+1.e-9*max(1.,f.n*lesson.stats['prim'])))**.5
        possible=h-lesson.d+rad*np.sqrt(norm2code+norm2mem)
        if a:
            extra=h-lesson.portable+rad*np.sqrt(pa**2*norm2code+pm**2*norm2mem)
            possible=np.maximum(possible,extra)
        risk=unknown&(possible>=-1.e-9)
        need=np.unique(np.r_[I[risk],J[risk]])
        must=need[~known[need]]
        if len(must)and trial==5:must=np.flatnonzero(~known)
        events.append(dict(n=f.sz,known=int(sum(known)),add=len(must),patch=int(sum(risk)),
                       rad=rad,steps=lesson.stats['steps'],maximum=float(max(possible[unknown],default=-1.))))
        if not len(must):break
        cache.get([C[j]for j in must],'resolve_'+mode)
        start=lesson.state
    else:raise AssertionError('unresolved optimality test')
    assert not (lesson.slope[unknown]>0.).any()
    assert not (lesson.gradient[~known]!=0.).any()
    return lesson,center,events,dict(t=t,raw=returned,known=known)
def refresh(q,meta,cache,served=False):
    result={};cal=[];history={};access={}
    for k in MODES:
        fit,c,h,r=current(q,meta.channels[k],cache,k,served)
        result[k]=fit;cal.append(c);history[k]=h;access[k]=r
    return SimpleNamespace(models=result,cal=cal,history=history,raw=access,state=meta.issue(result))
def choose(q,meta,result,idx):
    rng=np.random.default_rng(q.seed+1009*idx)
    stats={};dist={};aux={}
    for k in MODES:
        f=meta.channels[k].f
        l=result.models[k];r=result.raw[k]
        c=l.spec.floor*(1.-r['t']**2)/result.cal[cal_key(k)][1]
        p=f.p
        unif=p.within();unif=unif/unif.sum()
        weight=l.slope.copy()
        if q.loss=='anchor':weight*=c[f.pos]+c[f.neg]
        used='profile'
        if q.policy=='hard':
            w=p.worst(r['raw'][f.neg]-r['raw'][f.pos])
            weight=w/w.sum();used='hard'
        if q.policy=='off':used='off'
        elif q.policy=='uniform':used='uniform'
        elif weight.sum()<=1.e-8:used='off'if q.policy=='skip'else'uniform'
        if used=='off':dist[k]=None
        elif used=='uniform':dist[k]=unif
        else:
            mass=weight/weight.sum()
            dist[k]=(1.-q.explore)*mass+q.explore*unif
        stats[k]=dict(used=used,mass=float(weight.sum()),active=int(sum(weight>0.)),tasks=f.n)
        aux[k]=(c,r)
    plan=[];witness={}
    for step in range(q.steps):
        k=MODES[step%2];f=meta.channels[k].f
        if dist[k]is None:continue
        ix=rng.choice(len(f.pos),q.pairs,replace=True,p=dist[k])
        a,b=f.pos[ix],f.neg[ix];c,r=aux[k]
        # The anchored option is used only when the requisite returns have actually been observed.
        use=q.loss=='anchor'and stats[k]['used']=='profile'and not q.explore
        if use:assert (r['known'][a]&r['known'][b]).all()
        weight=c[a]/np.maximum(c[a]+c[b],1.e-30)
        params=np.stack([r['raw'][a],r['raw'][b],weight],axis=1)
        keys=[f.p.pairs[j]for j in ix]
        plan.append(dict(mode=k,step=step,index=ix.tolist(),pairs=[[u,list(i),list(j)]for u,i,j in keys],
                        kind='anchor'if use else'pair',params=params.tolist()))
    return dict(batches=plan,selectors=stats)
def test(a):
    from budget_prep import setup,replay
    from score_cert import squash
    from refit_cover import optimal
    v=replay(setup('1',a,'draw'))
    ids=dict(list(v.plans.items())[:113])
    data={u:v.vals[u]for u in ids}
    bs=v.bs;book=v.book
    meta=Meta(bs,book,ids)
    q=SimpleNamespace(**dict(cost='normal',price=.003,memory=4.,program=.25,alpha=.2,cal=32,teacher=False,
       seed=299,steps=24,pairs=16,loss='anchor',explore=0.))
    for policy in ['live','portable','uniform']:
        q.policy=policy
        def reveal(keys,k):return [v.vals[u][e]for u,e in keys]
        trials=[]
        for way in ['sparse','full']:
            q.acquire=way;cache=Scores(reveal)
            result=refresh(q,meta,cache)
            selections=choose(q,meta,result,0)
            assert len(selections['batches'])==24
            trials.append(result)
        d=max(max(abs(trials[0].models[k].d-trials[1].models[k].d))for k in MODES)
        assert d<.01
        print('calibrated',a,policy,d,[len(r.history['node'])for r in trials],flush=True)
        if policy=='portable':
            dev=v.dev
            cheap,bounds=result.state.emit(bs,book,dev)
            c0,c1=Scores(reveal),Scores(reveal)
            sl=serve(dev,cheap,bounds,result.cal,c0)
            full=serve(dev,cheap,bounds,result.cal,c1,dense=True)
            n=0
            for u,b in dev.items():
                assert list(alternatives(b,sl[u]))==list(alternatives(b,full[u]))
                n+=len(list(alternatives(b,full[u])))
            print('verified full prefixes',a,len(dev),n,len(c0.values),len(c1.values),flush=True)
if __name__=='__main__':
    for a in 'mh':test(a)


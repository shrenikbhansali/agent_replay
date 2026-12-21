"""310. Grow one rule-and-record predictor per step. No feedback access."""
import time,math,numpy as np
from dataclasses import dataclass
from types import SimpleNamespace
from shop_trials import MODES,METHODS,ROOT,Lesson,lex
from shop_action import Browser,parts,stripped
from agent_signals import Problems,represent
from archive_fit import Factor
from successor import fit_pair,Spec
from fresh_fit import transform
def slot(d):
    # Position means the search template, the visible row rank or a local option's order by lexical compliance.
    if d.kind=='select':return np.argsort(np.argsort(-np.asarray(d.naive),kind='stable'),kind='stable')
    return np.asarray(d.rank,dtype=int)
def key(w,d):
    x=' '.join(parts(stripped(w.tasks[d.uid]['instruction'])))
    if d.kind=='select':x+=' '+d.key[-1]
    return x
def terms(a):
    return Spec(gate='fixed',floor=a.beta,charge=a.charge,premium=a.target,r=a.target,
       price=a.price,M=a.memory,R=a.program)

@dataclass
class Channel:
    mode:str
    episodes:list
    keys:list
    f:Factor
    A:np.ndarray
    texts:list
    def fit(self,params,reader,alpha,view='portable'):
        f=self.f
        z=reader.values(self.texts,'archive_'+self.mode)
        cal=(float(z.mean()),max(.1,float(z.std())))
        t=transform(z,cal)
        try:
            s=fit_pair(f,self.A,t,params,alpha=alpha,view=view,limit=1700)
        except AssertionError:
            s=fit_pair(f,self.A,t,params,alpha=alpha,view=view,limit=6000,tol=1.e-14)
        assert len(s.coef)==self.A.shape[1]
        assert s.mem.shape==(f.n,f.d)
        return Head(self,s,cal,z,t)
def make(w,archive,mode):
    rows=[v for v in archive if v.d.kind==mode]
    assert rows and len({b.d.uid for b in rows})==len(rows)
    keys=[key(w,v.d)for v in rows]
    pairs=[];idx=[];pos=[];neg=[];A=[];msg={}
    for i,v in enumerate(rows):
        d=v.d;sl=slot(d);a=v.yes
        for b in v.rejected:
            pairs.append((i,a,b));idx.append(i);pos.append(sl[a]);neg.append(sl[b])
            A.append(np.asarray(d.feats[a])-d.feats[b])
            for j in (a,b):msg[i,sl[j]]=d.texts[j]
    k={'open':10,'select':6,'search':4}[mode]
    p=Problems(mode,k,list(range(len(rows))),pairs,np.array(idx),np.array(pos),np.array(neg))
    x,_=represent(keys,[])
    gram=(x@x.T).toarray()**2
    f=Factor(p,gram,stabilize=1.e-6)
    assert max(f.ids)<k and min(f.ids)>=0 and set(f.pos).isdisjoint(f.neg)
    texts=[msg[u,j]for u,j in zip(f.cases,f.ids)]
    return Channel(mode,rows,keys,f,np.array(A),texts)
@dataclass
class Head:
    base:Channel
    fit:object
    cal:tuple
    z:np.ndarray
    t:np.ndarray
    def store(self):
        return dict(mode=self.base.mode,uids=[v.d.uid for v in self.base.episodes],
           cal=self.cal,code=self.fit.coef.tolist(),mem=self.fit.mem.tolist(),stats=self.fit.stats)
    def external(self,w,ds):
        n=len(ds)
        assert n and ds[0].kind==self.base.mode
        x,y=represent(self.base.keys,[key(w,d)for d in ds])
        mem=self.fit.spec.M*((y@x.T).toarray()**2@self.fit.mem)
        codes=np.vstack([np.array(d.feats)for d in ds])@self.fit.coef
        i=0;out=[]
        for u,d in enumerate(ds):
            v=len(d.texts)
            out.append((codes[i:i+v],mem[u,slot(d)]))
            i+=v
        assert i==len(codes)
        return out

DEPLOYS=('full','model','bare','rules','portable','episodic','mixed','fixed')
class Version:
    def __init__(self,parts):self.parts=parts
    def save(self):return {k:z.store()for k,z in self.parts.items()}
    def point(self,w,reader,arm='full',screen=False):
        assert arm in DEPLOYS
        def scores(ds):
            mode=ds[0].kind;h=self.parts[mode];b=h.fit.spec.floor
            assert all(d.kind==mode for d in ds)
            values=h.external(w,ds)
            prior=lex(w)(ds)if arm in ('mixed','fixed')else None
            need=[];returns=[]
            for j,(d,(code,mem))in enumerate(zip(ds,values)):
                cheap=dict(full=code+mem,bare=code+mem,rules=code,portable=code,episodic=mem,
                            mixed=code+mem,model=np.zeros(len(code)),fixed=code)[arm]
                if prior is not None:cheap=cheap+.5*np.asarray(prior[j])
                returns.append(cheap.copy())
                if arm in ('bare','rules','episodic')or len(code)==1:continue
                if screen:
                    ix=np.flatnonzero(cheap>=np.max(cheap)-2.*b-1.e-9)
                    if len(ix)==1:continue
                else:ix=range(len(code))
                need.extend((j,i)for i in ix)
            if need:
                z=reader.values([ds[j].texts[i]for j,i in need],arm+'_'+mode)
                delta=b*transform(z,h.cal)if arm!='model'else z
                for (j,i),a in zip(need,delta):returns[j][i]+=a
            return returns
        return scores
    def issue(self,w,reader,arm,screen=True):
        rep=self.point(w,reader,arm,screen=screen)
        return w.run(w.uids,lambda ds:[int(np.argmax(x))for x in rep(ds)])
def shapes(w,archive):
    return {k:make(w,archive,k)for k in MODES}
def refit(params,channels,reader,alpha,view='portable'):
    return Version({k:channels[k].fit(params,reader,alpha,view)for k in MODES})
def choose(a,v,block):
    """Same number of sampled comparisons in each kind. Skip the update only for no-practice policies."""
    if a.policy=='off':return dict(samples=[],selectors={})
    assert a.steps%3==0
    rng=np.random.default_rng(a.seed+1009*block)
    samples=[]
    cdfs={}
    info={}
    params={}
    for k,h in v.parts.items():
        f=h.base.f
        idx=f.pos;jdx=f.neg
        anchor=False
        if a.policy=='uniform':mass=f.p.within()
        elif a.policy=='hard':
            mass=f.p.worst(h.z[jdx]-h.z[idx])
        elif a.policy=='returns':
            mass=np.array([row.high-x for row in h.base.episodes for x in row.low])
        else:
            assert a.policy in ('local','portable','neural')
            s=h.fit.spec.floor*(1.-h.t**2)/h.cal[1]
            anchor=a.loss=='anchor'
            mass=h.fit.slope
            if anchor:mass=mass*(s[idx]+s[jdx])
            if float(mass.sum())<1.e-10:mass=f.p.within();anchor=False
        pars=np.zeros((len(idx),3),float)
        if anchor:
            pars[:,0]=h.z[idx];pars[:,1]=h.z[jdx]
            pars[:,2]=s[idx]/(s[idx]+s[jdx])
        params[k]=pars
        weights=mass/mass.sum()
        assert np.isfinite(weights).all()and np.all(weights>=0.)
        z=np.cumsum(weights)
        cdfs[k]=z/z[-1]
        info[k]=dict(anchor=anchor,n=len(idx),ess=1./float(weights@weights),active=int((mass>1.e-9).sum()),cdf=cdfs[k].tolist())
    for j in range(a.steps):
        k=MODES[j%3];draws=rng.random(a.pairs)
        ix=np.searchsorted(cdfs[k],draws,side='right')
        samples.append(dict(mode=k,index=ix.tolist(),draws=draws.tolist(),
               anchor=info[k]['anchor'],params=params[k][ix].tolist()))
    return dict(samples=samples,selectors=info)
def batch(v,row):
    d=v.parts[row['mode']].base
    return [d.texts[j]for i in row['index']for j in (d.f.pos[i],d.f.neg[i])]
def strategy(a):
    return (a.alpha if a.policy in ('portable','neural')else 0.,'neural'if a.policy=='neural'else'portable')
def deploy(a):
    return (a.alpha if a.deploy=='portable'else 0.,'portable')

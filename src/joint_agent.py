"""Code, episodic state and neural amplitudes, from accepted proposals only."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from joint_fit import fit,Spec,fields,coordinates,gather,matrix
from rule_program import build,similarity
from live_policy import Issued
from graph_store import sha,write,read
from refit_cover import optimal

MODES=('node','typed_tree')

@dataclass
class Kernel:
    f:object
    A:np.ndarray
    names:tuple
    coords:list
    mats:dict
    book:dict
    def features(self,kind):
        if kind not in self.mats:self.mats[kind]=matrix(self.f,self.book,self.coords,kind)
        return self.mats[kind]
    def solve(self,obs,p,**kw):
        return fit(self.f,self.A,self.features(p.gate),gather(self.coords,obs),p,**kw)
    def validate(self,obs,y):
        f=self.f;C=self.coords
        t=gather(C,obs)
        I,J=f.pos,f.neg
        delta=y.b*t
        calls=self.call_count(y,t)
        # The displayed memory comes from a coefficient on each approved example. Its correction
        # on that same example includes the small diagonal jitter used to train the RKHS.
        d=self.A@y.coef+f.contrasts(y.spec.M*f.K@y.mem)
        assert np.allclose(d,y.d,rtol=1.e-10,atol=1.e-10)
        assert np.allclose(y.h,y.spec.r-d+delta[J]-delta[I],rtol=1.e-10,atol=1.e-10)
        assert np.allclose(y.b,y.spec.floor+self.features(y.spec.gate)@y.amp)
        return calls
    def call_count(self,y,t):
        f=self.f
        must,opt=y.certificate(f,t)
        pos,neg=f.pos,f.neg
        potential=y.spec.r-y.d+y.b[pos]+y.b[neg]>0.
        needed=set(pos[potential])|set(neg[potential])
        assert must|opt<=needed
        return dict(nend=f.sz,must=len(must),optional=len(opt),static=len(needed),
            minfrac=(len(must)+len(opt))/f.sz,naive=len(needed)/f.sz)
    def rules(self,w):return {k:float(z)for k,z in zip(self.names,w)if abs(z)>1.e-10}

@dataclass
class State:
    plan:Issued
    amplitude:dict
    laws:dict
    def widths(self,book,keys):
        result={}
        for u in keys:
            scores={}
            for k in MODES:
                p=Spec(**self.laws[k])
                scores[k]=p.floor+fields(book[u],k,p.gate)@np.asarray(self.amplitude[k])
            a=scores['typed_tree']
            np.fill_diagonal(a,scores['node'])
            assert np.isfinite(a).all()and (a>0.).all()
            result[u]=a
        return result
    def emit(self,bs,book,dev,**kw):
        z={u:np.zeros(b.ids.shape)for u,b in dev.items()}
        return self.plan.scores(bs,book,dev,z,**kw),self.widths(book,dev)
    def export(self,out,idx):
        return dict(plan=self.plan.publish(out,idx),amplitude=self.amplitude,laws=self.laws)
    @staticmethod
    def load(out,idx,meta):
        from live_policy import restore
        return State(restore(out,idx,meta['plan']),meta['amplitude'],meta['laws'])

class Meta:
    def __init__(self,bs,book,plans):
        self.bs=bs;self.plans=plans;self.book=book
        factors,cols=build(bs,plans,book)
        self.channels={k:Kernel(f,cols[k][1],cols[k][0],coordinates(f),{},book)for k,f in factors.items()}
        assert set(MODES)==set(self.channels)
    def train(self,obs,p,**kw):
        return {k:ker.solve(obs,p[k]if isinstance(p,dict)else p,**kw)for k,ker in self.channels.items()}
    def issue(self,results,check=True):
        program={k:self.channels[k].rules(q.coef)for k,q in results.items()}
        mem=sum(q.spec.M*q.mem for q in results.values())
        inst=Issued(list(self.plans),program,np.zeros(mem.shape[1]),mem,'cost', {k:q.stats for k,q in results.items()})
        state=State(inst,{k:q.amp.tolist()for k,q in results.items()},{k:q.spec.meta()for k,q in results.items()})
        if check:
            outputs={u:self.book[u].emit(program)for u in self.plans}
            widths=state.widths(self.book,self.plans)
            for k,v in results.items():
                chan=self.channels[k]
                f=chan.f
                diff=f.p.gaps(outputs,0.)+f.contrasts(f.K@mem*-1.)
                assert np.max(abs(diff+v.d))<1.e-7,np.max(abs(diff+v.d))
                assert np.allclose(gather(chan.coords,widths),v.b,atol=1.e-8,rtol=1.e-9)
        return state


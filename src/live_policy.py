"""One-bit experience to memory, program and weight updates. No reference data."""
import numpy as np,sys
from dataclasses import dataclass
from rule_program import derive,build,similarity,apply
from agent_signals import addresses
from profile_schedule import distribution,probabilities,MODES
from archive_fit import lse
from live_data import pack,unpack,sha,read,write,required,markers
from compiled_rules import rulebook
from pathlib import Path
PRICES={'both':(.25,.005,0.,4.),'program':(.25,.005,0.,0.),'memory':(0.,0.,0.,4.),
    'none':(0.,0.,0.,0.),'dense':(.25,0.,0.,4.),'plus':(.25,.005,1.,4.),
    'light':(.25,.001,0.,4.),'id':(0.,0.,1.,4.),'shared':(0.,0.,1.,0.)}
SERVE=tuple(PRICES)+('independent',)
PRACTICE=('uniform','ce','hard','flow','flowmix','walk','draw','step','relative','same','bare','code','past','address','augmented','off')
def policy(practice):
    if practice in ('uniform','ce','hard','flow','flowmix','walk','off'):return None
    return {'bare':'none','code':'program','past':'memory','address':'id','augmented':'plus'}.get(practice,'both')
def criterion(practice):
    if practice=='off':return 'off'
    if practice=='same':return 'corrected'
    if practice in ('ce','step','relative'):return practice
    return 'draw'
@dataclass
class Issued:
    keys:list
    program:dict
    shared:np.ndarray
    records:np.ndarray
    policy:str
    budget:dict
    def state(self):
        return dict(keys=self.keys,program=self.program,policy=self.policy,budget=self.budget,
             nnz=int(np.count_nonzero(self.records)),live=int(np.sum((np.abs(self.records)>1.e-6).any(axis=-1))),
             code=sum(len(z)for z in self.program.values()),memsize=int(self.records.nbytes))
    def publish(self,out,stage):
        x=out/f'memory{stage}.npz'
        np.savez_compressed(x,shared=self.shared,records=self.records)
        return dict(**self.state(),checksum=sha(x))
    def scores(self,bs,book,group,raw,program=True,memory=True,permutation=None):
        assert set(self.keys).isdisjoint(group)
        k=similarity(bs,self.keys,group)[1]
        if permutation is not None:k=k[:,permutation]
        return apply(group,raw,book,self.program if program else None,
                 self.shared if program else None,k@self.records if memory else None)
def restore(out,stage,info):
    file=out/f'memory{stage}.npz'
    assert info['checksum']==sha(file)
    with np.load(file)as arrays:
        return Issued(info['keys'],info['program'],arrays['shared'],arrays['records'],info['policy'],info['budget'])
def reconstruct(ss,key):
    idx=sum(z.external.shared for z in ss.models.values())
    mem=sum(z.external.m*z.external.residual for z in ss.models.values())
    return Issued(list(next(iter(ss.basis.values())).p.uids),ss.artifacts(),idx,mem,key,ss.budgets())
class Archive:
    def __init__(self,bs,book,plans):
        self.plans=plans;self.bs=bs;self.book=book
        self.basis,self.coeff=build(bs,plans,book)
        self.keys=list(plans)
        self.empty=addresses(plans,bs,0)
        self.raw=None;self.models={}
    def refresh(self,raw):
        self.raw=raw
        self.models={}
        return self
    def solve(self,key):
        if key not in self.models:
            assert self.raw is not None
            r,price,h,m=PRICES[key]
            self.models[key]=derive(self.basis,self.book,self.coeff,self.raw,R=r,price=price,M=m,H=h)
        return self.models[key]
    def issue(self,serve):
        if serve=='independent':
            p=reconstruct(self.solve('program'),'program')
            m=reconstruct(self.solve('memory'),'memory')
            return Issued(self.keys,p.program,p.shared,m.records,serve,dict(program=p.budget,memory=m.budget))
        return reconstruct(self.solve(serve),serve)
    def data(self,mode,practice,seed,steps,batch,T=.3):
        f=self.basis[mode];p=f.p
        rng=np.random.default_rng(seed)
        gap=p.gaps(self.raw)
        assert np.isfinite(gap).all()
        stats={};fallback=False
        base=p.within()
        uni=base/base.sum()
        proposal=uni
        corrected=gap
        fixed=None
        which=policy(practice)
        if which:
            z=self.solve(which).models[mode]
            corrected=z.corrected;stats=z.stats
            lp,_=probabilities(corrected/T,p.cases,f.n)
            proposal=distribution(p,lp)
        elif practice=='hard':
            w=p.worst(gap)
            proposal=w/w.sum()
        elif practice in ('flow','flowmix','walk'):
            costs=p.flow(self.raw,self.empty,0.,.5)
            w=np.maximum(0.,costs.flow)
            stats=dict(primary=float(costs.value),mass=float(w.sum()),used=int(sum(w>0.)))
            if w.sum()>1.e-10:
                proposal=w/w.sum()
                if practice=='flowmix':proposal=.8*proposal+.2*uni
                if practice=='walk':
                    import graph_cycles,short_walks
                    groups,fit=short_walks.decompose(p,self.raw,self.empty,0.)
                    assert np.allclose(fit.flow,costs.flow)
                    try:
                        sched,cover,used=graph_cycles.pack(groups,steps,batch,rng)
                        fixed=np.array([[k for j in row for k in groups[j]['group']]for row in sched])
                        stats.update(cover=cover,coverage=used)
                    except AssertionError:
                        # A collection of long walks need not exactly tile a minibatch.
                        stats['cannot_tile']=True
                        fallback=True
            else:fallback=True
        else:assert practice in ('uniform','ce')
        assert np.min(proposal)>=0 and np.isclose(proposal.sum(),1.)
        ix=rng.choice(len(proposal),size=(steps,batch),p=proposal)if fixed is None else fixed
        assert ix.shape==(steps,batch)
        lp,lc=probabilities(corrected/T,p.cases,f.n)
        # Selected indices have strictly positive proposal mass.
        assert (proposal[ix]>0).all()
        items=[]
        for sel in ix:
            params=np.column_stack([gap[sel]-.5,lp[sel],lc[sel],1/(proposal[sel]*f.n),corrected[sel]])
            pairs=[[p.pairs[j][0],list(p.pairs[j][1]),list(p.pairs[j][2])]for j in sel]
            items.append(dict(mode=mode,pairs=pairs,idx=sel.tolist(),params=params.tolist(),tau=T))
        st=dict(mode=mode,fit=stats,used=int(np.unique(p.cases[ix]).size),distinct=int(np.unique(ix).size),
           n=f.n,pairs=len(gap),fallback=bool(fallback),raw=float(np.mean(gap[ix])),residual=float(np.mean(corrected[ix])))
        return items,st
    def trainplan(self,practice,seed,stage,steps=24,batch=16):
        assert steps%2==0 and practice in PRACTICE
        if practice=='off':return dict(batch=0,batches=[],stats=[])
        batches=[None]*steps;stats=[]
        for j,s in enumerate(MODES):
            batches[j::2],meta=self.data(s,practice,seed+stage*10663+j*7829,steps//2,batch)
            stats.append(meta)
        return dict(batch=batch,batches=batches,stats=stats)
def check():
    from live_data import AREACODES,PassBit,original,start,blocks,boards,approved,logapproved
    for a in 'mh':
        area=AREACODES[a];bs=boards(area,'stream')
        group,nxt=blocks(bs)[:2]
        oracle=PassBit(area,bs);prior=original('olmo1',a,bs)
        book={u:rulebook(b,area)for u,b in {**group,**nxt}.items()}
        approved0=approved(oracle.batch(group,start(area,group,prior)))
        vals=unpack(bs,approved0,pack(bs,approved0,prior,approved0),approved0)
        fitting=Archive(bs,book,approved0).refresh(vals)
        for p in PRACTICE:
            sched=fitting.trainplan(p,286,0)
            assert sched==fitting.trainplan(p,286,0)
            assert all(v in logapproved(approved0)for b in sched['batches']for v,*_ in b['pairs'])
            print('ok',a,p,[s['distinct']for s in sched['stats']],flush=True)
        for s in SERVE:
            new=fitting.issue(s)
            pred=new.scores(bs,book,nxt,prior)
            print('issued',a,s,new.state()['code'],markers(PassBit(area,bs).batch(nxt,pred)),flush=True)
if __name__=='__main__':check()

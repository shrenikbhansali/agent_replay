"""Exact conditional variances on a fixed square, integrated over randomized routing."""
from stats_io import *
import square as sq
from rare_risk import split_tables,pack,var_simple,get_cases
from functools import lru_cache
from dataclasses import dataclass
import argparse
import time


def logs(t):
    return np.stack([t[:,j//2,p] for j,p in enumerate(sq.PAIR)],axis=1)


@dataclass
class Half:
    t:np.ndarray
    other:np.ndarray

    def __post_init__(self):
        self.total=self.t.sum(1)
        self.n=int(self.total[0].sum())
        self.truth=self.total@sq.SCORE/self.n
        self.s=logs(self.t)
        self.m=self.s.sum(-1)
        self.c=logs(self.other).sum(-1)
        self.side=self.m.reshape(-1,2,2).sum(-1)
        self.edge=self.side.min(1)==0
        self.size=np.repeat(self.side,2,axis=1)
        self.prop=self.m/self.size.clip(1)
        self.var=self.s.prod(-1)/np.maximum(1,self.m*(self.m-1))
        self.marg=(self.c[:,1::2]+.5)/(self.c[:,1::2]+self.c[:,::2]+1)
        x,y=self.marg.T
        self.working=sq.joint(x,y,x*y)
        self.mean=self.working@sq.SCORE
        self.mu=(sq.A@(self.working[:,:,None]*sq.SCORE))/(self.working@sq.A.T)[:,:,None]
        self.vref=self.working[:,sq.PAIR].prod(-1)/(self.working[:,sq.PAIR].sum(-1)**2)

    def candidate(self,b,lib):
        size,d=lib.get(self.c,b)
        paid=sq.redistribute(size,self.m,b)
        u=sq.edge_weights(sq.SCORE,d)
        return self.score(b,d,u,paid)

    def score(self,b,d,u,paid):
        # Given all assignments, each covered stratum is a uniform population.
        coeff=.5/np.maximum(1,self.side)
        mean=(
            ((self.t@sq.SCORE+np.einsum('rbs,rsj,b->rbj',self.t,d,[1,-1]))*coeff[:,:,None]).sum(1))
        err=mean-self.truth
        factor=np.maximum(0.,1/np.maximum(1,paid)-1/np.maximum(1,self.m))
        assert np.max(np.abs(u*((paid==0)&(self.m>0))[:,:,None]))<1e-7
        var=((self.prop**2*self.var*factor)[:,:,None]*(u*u)).sum(1)
        if self.edge.any():
            err[self.edge]=0.
            var[self.edge]=var_simple(self.n,self.total[self.edge])*(1/b-1/self.n)
        return err,var,np.repeat(b,len(err))

    def control(self,b,which):
        """Uniform fixed-B draws with product imputation or Rao--Blackwellization."""
        n=self.n
        p=b/n
        h=self.mu
        if which=='inverse':
            # Closed form for the independent working law. At all logs, A^T h
            # averages one conditional score and the opposite marginal mean.
            h=(2*h-(1-p)*self.mean[:,None,:])/(1+p)
        avg=sq.A.T@h
        f=sq.SCORE[sq.PAIR]
        val=h[:,:,None,:]
        if which=='aipw':
            z=f-val
            err=np.zeros_like(self.truth)
        else:
            ao=avg[:,sq.PAIR,:]
            z=f-ao+p*(ao-val)
            err=(1-p)*np.einsum('rla,rlaj->rj',self.s,val-ao)/n
        m=np.einsum('rla,rlaj->rj',self.s,z)
        v=np.einsum('rla,rlaj->rj',self.s,z*z)
        var=(1/b-1/n)*((v-m*m/n)/(n-1)).clip(0.)
        return err,var,np.repeat(b,len(err))

    def stratified(self,b,individual):
        """Neyman within the four eligible symbol strata, conditional on the logs."""
        n=self.n
        M=self.m
        v=self.vref
        delta=sq.C@sq.SCORE
        used=np.zeros((len(M),4))
        risk=np.zeros((len(M),4))
        for j in (range(4) if individual else (None,)):
            size=(np.abs(delta[:,j]) if individual else np.linalg.norm(delta,axis=1))
            eligible=M*(size[None,:]>0)
            goal=np.minimum(eligible.sum(1),b)
            assert (goal>=np.sum(eligible>0,axis=1)).all()
            active=(eligible>0).astype(int)
            left=goal-active.sum(1)
            # One compulsory draw, capped proportional fill, then largest remainders.
            w=eligible*np.sqrt(v)*size[None,:]
            pending=(eligible-active).astype(float)
            h=active.astype(float)
            for _ in range(5):
                rate=np.where(pending>1e-8,w,0.)
                inc=rate/np.maximum(1e-25,rate.sum(1,keepdims=True))*(goal-h.sum(1)).clip(0.)[:,None]
                inc=np.minimum(inc,pending)
                pending-=inc;h+=inc
            assert np.max(abs(h.sum(1)-goal))<2e-6
            base=np.floor(h).astype(int)
            extra=goal-base.sum(1)
            rank=np.argsort(np.argsort(np.where(base<eligible,base-h,2.),axis=1,kind='stable'),axis=1,kind='stable')
            paid=base+(rank<extra[:,None])
            assert np.all(paid.sum(1)==goal) and np.all(paid<=M)
            fac=(1/np.maximum(1,paid)-1/np.maximum(1,M)).clip(0.)
            terms=((M/n)**2*fac*self.var)@(delta*delta)
            if individual:risk[:,j]=terms[:,j];used[:,j]=goal
            else:risk=terms;used[:]=goal[:,None]
        return np.zeros_like(risk),risk,used


@lru_cache(None)
def loadlib(percent,kind):return sq.Library(percent,kind)


def collect_one(key,pair,reps,seed,fracs=(2,5,10,25)):
    counts=np.bincount(pair[:,0]*2+pair[:,1],minlength=4)
    n=len(pair)
    assert n>=400
    d=dict(**key,n=n,**dict(zip(('n00','n01','n10','n11'),counts)),seed=seed)
    tabs=split_tables(counts,reps,np.random.default_rng(seed))
    halves=[Half(tabs[:,j],tabs[:,1-j]) for j in range(2)]
    for pc in fracs:
        B=int(n*pc/100)
        for name in ('sq_reg','sq_all','aipw','rb_aipw','inverse','neyman','neyman_individual'):
            results=[]
            for t,b in zip(halves,[(B+1)//2,B//2]):
                if name.startswith('sq_'):res=t.candidate(b,loadlib(pc,name[3:]))
                elif name.startswith('neyman'):res=t.stratified(b,name.endswith('individual'))
                else:res=t.control(b,name)
                results.append(res)
            err=sum(t.n/n*x[0] for t,x in zip(halves,results))
            var=sum((t.n/n)**2*x[1] for t,x in zip(halves,results))
            used=sum(x[2] for x in results)
            if used.ndim==1:used=used[:,None]
            yield from pack(dict(**d,percent=pc),name,B,err,var,used)


def cases(data,k):
    if data=='qa':
        import qa_grade as qa
        with np.load(qa.CACHE) as z:allrows=dict(z)
        for i,(key,y,_,_) in enumerate(qa.stream(allrows)):
            if key['order']=='native' and key['change']=='sft-to-dpo' and key['size']==str(k):
                yield key,(y>0).astype(int),3421031+239*i
    else:
        for i,(key,y) in enumerate(get_cases(data)):
            yield key,y,920071+817*i


def main():
    p=argparse.ArgumentParser()
    p.add_argument('dataset')
    p.add_argument('size',type=int,nargs='?',default=0)
    p.add_argument('--reps',type=int,default=16384)
    p.add_argument('--quick',action='store_true')
    a=p.parse_args()
    name=a.dataset+('_'+str(a.size) if a.size else '')
    rows=[]
    tic=time.monotonic()
    for key,y,seed in cases(a.dataset,a.size):
        print('starting',key,len(y))
        out=list(collect_one(key,y,a.reps,seed))
        for pc in [2,10]:
            print(key['split'],pc,'regression',[(r['method'],round(100*r['rmse'],4)) for r in out if r['task']=='regression' and r['percent']==pc])
        rows+=out
        print('elapsed',round(time.monotonic()-tic,2))
        if a.quick:break
    write('square/'+name+('_quick' if a.quick else '')+'.csv',rows)


if __name__=='__main__':main()

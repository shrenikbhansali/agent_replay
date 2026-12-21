"""Executable adaptive ranking policies. Only input to update is the realized transcript.

An option is an integer index into the legal Cartesian product of one service.
A request supplies an equivalence class per option (settings producing the same
action after overrides). Return the chosen option and read exactly one bit.
No inventory, training examples, counts, or other users' linked labels.
"""
from itertools import product
import numpy as np

PROGRAMS=('center','raw','additive','standard','frequency','kernel','ridge','posterior')

def weights(loss):
    s=np.exp(loss.min(axis=-1,keepdims=True)-loss)
    return s/s.sum(-1,keepdims=True)

class Proposals:
    """Vectorized across independent streams. Update after each fully resolved visitor."""
    def __init__(self,logp,levels,batch):
        self.raw=q=np.asarray(logp,np.float64)
        n,d=q.shape
        options=np.array(list(product(*map(range,levels))))
        assert options.shape==(d,len(levels)) and np.isfinite(q).all()
        z=q-q.mean(axis=0)
        self.center=z
        x=z-z.mean(axis=1,keepdims=True)
        self.x=x/np.maximum(np.sqrt((x*x).mean()),1e-8)
        self.add=np.zeros_like(z)
        self.std=np.zeros_like(z)
        self.fields=[]
        for a,k in enumerate(levels):
            f=options[:,a]
            part=np.array([x[:,f==v].mean(1)for v in range(k)]).T
            self.add+=part[:,f]
            self.std+=(part/max(np.sqrt(np.mean(part**2)),1e-8))[:,f]
            self.fields.append((f,k))
        self.sim=np.exp(-np.mean((self.x[:,None]-self.x[None])**2,axis=-1))
        self.labels=np.zeros((batch,n,d))
        self.pop=np.zeros((batch,d))
        self.identity=np.eye(d)
        self.metric=np.tile(np.eye(d)[None,:,:]/d,(batch,1,1))
        self.coef=np.tile(np.eye(d)[None,:,:]/np.sqrt(d),(batch,1,1))
        self.stream=np.arange(batch)
        self.loss=np.zeros((batch,len(PROGRAMS)))
        self.row=None

    def offers(self,row):
        assert self.row is None and row.shape==self.stream.shape
        assert not self.labels[self.stream,row].any()
        self.row=row
        y=np.einsum('bi,bij->bj',self.x[row],self.coef)
        near=np.einsum('bi,bij->bj',self.sim[row],self.labels)
        prior=np.zeros_like(y)
        for f,k in self.fields:
            cnt=np.stack([self.pop[:,f==v].sum(1)for v in range(k)],1)
            prior+=np.log1p(cnt)[:,f]
        votes=np.stack([self.center[row],self.raw[row],self.add[row],self.std[row],
                    self.pop,near,y,self.std[row]+prior],1)
        assert votes.shape==(len(row),len(PROGRAMS),y.shape[1])
        return np.round(votes,10)

    def learn(self,identified,loss):
        assert self.row is not None and loss.shape==self.loss.shape
        assert identified.shape==self.stream.shape
        i=self.row
        x=self.x[i]
        y=self.identity[identified]
        part=np.einsum('bij,bj->bi',self.metric,x)
        gain=part/(1+np.einsum('bi,bi->b',part,x))[:,None]
        self.metric-=gain[:,:,None]*part[:,None,:]
        err=y-np.einsum('bi,bij->bj',x,self.coef)
        self.coef+=gain[:,:,None]*err[:,None,:]
        self.labels[self.stream,i]=y
        self.pop+=y
        self.loss+=loss
        self.row=None

def rerun(values,proposals,choice):
    """Exact counterfactual cost for one fixed sequence of request partitions."""
    cost=0
    live=set(range(proposals.size))
    for classes in values:
        guess=max(sorted(live),key=proposals.__getitem__)
        ok=classes[guess]==classes[choice]
        cost+=not ok
        live={i for i in live if (classes[guess]==classes[i])==ok}
    assert live=={choice}
    return cost

class ReceiptAgent:
    """Reference interface for one customer stream. Each partition can be a list of rendered calls."""
    def __init__(self,logp,levels,seed):
        assert len(logp)==len(levels)
        self.tables=[Proposals(x,f,1)for x,f in zip(logp,levels)]
        self.rng=np.random.default_rng(seed)
        self.open=False
        self.waiting=None
    def begin(self,customer):
        if self.open:raise ValueError("finish the previous visitor")
        self.values=[[]for _ in self.tables]
        self.proposals=[v.offers(np.array([customer]))[0]for v in self.tables]
        self.p=[weights(v.loss[0])for v in self.tables]
        self.selected=[self.rng.choice(len(PROGRAMS),p=p)for p in self.p]
        self.live=[list(range(u.shape[1]))for u in self.proposals]
        self.open=True
    def request(self,service,classes):
        if not self.open or self.waiting is not None:raise ValueError("out of sequence")
        t=service
        assert len(classes)==self.proposals[t].shape[-1]
        self.values[t].append(tuple(classes))
        order=self.proposals[t][self.selected[t]]
        option=max(self.live[t],key=order.__getitem__)
        self.waiting=(t,option)
        return classes[option]
    def observe(self,accepted):
        if type(accepted)is not bool or self.waiting is None:raise ValueError("one receipt is required")
        t,option=self.waiting
        c=self.values[t][-1]
        self.live[t]=[i for i in self.live[t]if (c[option]==c[i])==accepted]
        if not self.live[t]:raise ValueError("contradictory receipts")
        self.waiting=None
    def finish(self):
        if self.waiting is not None or not self.open:raise ValueError("unfinished request")
        if not all(len(v)==1 for v in self.live):raise ValueError("unresolved visit")
        full=[]
        for t,v in enumerate(self.tables):
            choice=self.live[t][0]
            loss=np.asarray([rerun(self.values[t],p,choice)for p in self.proposals[t]])
            full.append(loss)
            v.learn(np.array([choice]),loss[None,:])
        self.open=False
        return np.array(full)


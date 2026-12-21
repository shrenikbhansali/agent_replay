"""An executable repair policy using public simulated profile types and blind completion scores.

The only signal at deployment is a boolean receipt. This version favors transparent
computation of every constrained matching using a standard assignment solver.
"""
from collections import defaultdict
from itertools import product
import numpy as np
from scipy.optimize import linear_sum_assignment

def scores(schemas,roster,names,probes):
    """Compute evidence for each possible pairing from current-model scores only."""
    assert len(set(names))==len(names)==len(roster)
    assert all(set(schemas)==set(user)for user in roster)
    n=len(names)
    ci={a:i for i,a in enumerate(names)}
    table=defaultdict(dict)
    for q in probes:
        service=q['service'];name=q['customer']
        vals=np.asarray(q['logp'],float)
        assert np.isfinite(vals).all() and vals.max()<=0 and name in ci and service in schemas
        key=(name,service)
        assert q['menu']not in table[key]
        table[key][q['menu']]=vals
    r=np.zeros((n,n))
    parts={}
    for kind,spec in schemas.items():
        grid=list(product(*spec['options']))
        panels=[table[name,kind]for name in names]
        assert panels[0]and all(set(b)==set(panels[0])for b in panels)
        w=np.array([np.stack([p[v]for v in sorted(p)]).mean(0)for p in panels])
        assert w.shape==(n,len(grid))
        j=[grid.index(tuple(user[kind]))for user in roster]
        r+=w[:,j]
        parts[kind]=w
    return r,parts
def optimum(w):
    assert w.ndim==2 and w.shape[0]==w.shape[1] and len(w)
    row,col=linear_sum_assignment(w,maximize=True)
    return w[row,col].sum()
def force(w):
    """Best feasible score for each possible profile of the first caller."""
    if len(w)==1:return w[0].copy()
    alt=np.ones(len(w),dtype=bool)
    out=w[0].copy()
    for j in range(len(w)):
        alt[j]=False
        out[j]+=optimum(w[1:,alt])
        alt[j]=True
    return out
def by_cycles(w):
    """Equivalent all-client scores using shortest paths around an optimal matching."""
    a,b=linear_sum_assignment(w,maximize=True)
    assert np.array_equal(a,np.arange(len(w)))
    edge=w[a,b][:,None]-w[:,b]
    d=edge.copy()
    for i in a:d=np.minimum(d,d[:,i,None]+d[None,i,:])
    out=np.zeros_like(d,dtype=float)
    assert d.diagonal().min()>-1e-8
    out[:,b]=w[a,b].sum()-(edge+d.T)
    return out

def render(schema,profile,query):
    tool=query['tool'];f=schema[tool]['fields'];prefs=profile[tool]
    assert len(f)==1+len(prefs)and f[0]==query['key']
    values={f[0]:query['item'],**dict(zip(f[1:],prefs))}
    assert set(query['override']).issubset(f[1:])and all(
        query['override'][k]in schema[tool]['options'][f.index(k)-1] for k in query['override'])
    values.update(query['override'])
    return dict(name=tool,arguments=values)

class Roster:
    """Process one person at a time, ending a visit after behavioral resolution."""
    def __init__(self,schemas,roster,names,probes):
        self.schemas=schemas
        self.people=list(names)
        self.templates=list(roster)
        self.evidence,_=scores(schemas,roster,names,probes)
        self.bindings={}
        self.current=None
        self.pending=None
        self.losses=[]
    def begin(self,name):
        if self.current is not None:raise ValueError('unfinished visit')
        i=self.people.index(name)
        active=[i]+[j for j in range(len(self.people))if j!=i]
        self.rank=force(self.evidence[active])
        self.options=list(np.argsort(-self.rank,kind='stable'))
        self.current=name
    def propose(self,query):
        if self.current is None or self.pending is not None:raise ValueError('no active visit or unanswered proposal')
        acts={j:render(self.schemas,self.templates[j],query)for j in self.options}
        answer=acts[self.options[0]]
        self.pending={j for j in self.options if acts[j]==answer}
        return answer
    def observe(self,ok):
        if self.pending is None or type(ok)is not bool:raise ValueError('one boolean per proposed call')
        next0=[j for j in self.options if (j in self.pending)==ok]
        if not next0:raise ValueError('feedback incompatible with all profiles')
        if not ok:self.losses.append(self.rank[self.options[0]]-self.rank[next0[0]])
        self.pending=None
        self.options=next0
    def resolved(self):
        return self.current is not None and all(self.templates[i]==self.templates[self.options[0]]for i in self.options)
    def close(self):
        if not self.resolved()or self.pending is not None:raise ValueError('profile not determined')
        i=self.people.index(self.current)
        j=min(self.options)
        self.bindings[self.current]=self.templates[j]
        del self.people[i]
        del self.templates[j]
        self.evidence=np.delete(np.delete(self.evidence,i,0),j,1)
        self.current=None
    def recall(self,name,query):return render(self.schemas,self.bindings[name],query)


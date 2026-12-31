"""Locked WMT22 metric-selection decisions and passive table audit."""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
from dataclasses import dataclass
from pathlib import Path
import json,os,sys
import numpy as np
from rank2 import opponent_enroll as e, reader, short_table, trajectory
from rank2.decision import save

ROOT=e.ROOT
PLAN=ROOT/'prereg/rank2_opponent_trial.md'
HISTORY=ROOT/'prereg/rank2_opponent_history.json'
REPORTS=ROOT/'prereg/rank2_opponent_reports.json'
ASSESS=ROOT/'rank2/evidence/opponent_assess.json'
LPS=e.LPS
NAMES=e.JUDGES
RULES=('design','powers','even','end','pair')
DRAWS=20000
SEED=2026123251

def pins(stage):
    paths=[PLAN,e.MANIFEST,ROOT/'rank2/opponent.py',ROOT/'rank2/opponent_assess.py',
           ROOT/'rank2/test_opponent.py',ROOT/'rank2/opponent_enroll.py',ROOT/'rank2/trajectory.py',
           ROOT/'rank2/short_table.py',ROOT/'rank2/reader.py',ROOT/'rank2/decision.py']
    if stage!='history':paths.append(HISTORY)
    if stage=='assess':paths.append(REPORTS)
    return {str(p.relative_to(ROOT)):e.sha(p) for p in paths}

def sealed(lock):
    name='history' if lock==HISTORY else 'reports'
    assert lock in (HISTORY,REPORTS) and lock.is_file() and not lock.is_symlink()
    z=json.loads(lock.read_bytes())
    assert z['pins']==pins(name) and z['stage']==name and z['job'].isdigit()
    assert e.sha(e.MT/z['job']/lock.name)==e.sha(lock)
    return z

def numeric(file,indices,systems,n):
    # Check row membership before interpreting a token as a score.
    count=Counter()
    order={x:i for i,x in enumerate(systems)}
    ids={i:j for j,i in enumerate(indices)}
    assert len(ids)==len(indices)
    out=np.full((len(ids),len(order)),np.nan)
    with file.open('rb') as f:
        for line in f:
            tag,value=line.split()
            key=tag.decode()
            i=count[key]
            count[key]+=1
            if key in order and i in ids:
                out[ids[i],order[key]]=float(value)
    assert all(count[key]==n for key in systems) and np.isfinite(out).all()
    return out

def plurality(docs):
    # Returns a probability vector over slots. Repeats can have distinct grades.
    freq=Counter(docs)
    pos=[freq[v] for v in docs]
    eq=np.array(pos)==max(pos)
    return eq/eq.sum()

def first(values,names=NAMES,tol=0.):
    best=max(values)
    return min((j for j,v in enumerate(values) if best-v<=tol),key=lambda j:names[j])

@dataclass
class Panel:
    lang:str
    groups:np.ndarray
    convo:np.ndarray
    machines:tuple
    h:np.ndarray
    s:np.ndarray
    plural:np.ndarray

    def __post_init__(self):
        n,t=self.h.shape
        assert self.s.shape==(n,t,len(NAMES)) and self.plural.shape==self.h.shape
        assert len(self.groups)==len(self.convo)==n and len(self.machines)==t
        assert t>=8 and (self.h<=0).all() and (self.h==0).any()
        assert np.isfinite(self.h).all() and np.isfinite(self.s).all()
        self.y=self.h==0
        self.n,self.t=n,t
        self.mixed=(self.y.sum(1)>0)&(self.y.sum(1)<t)
        assert self.mixed.any()
        x,p,den,num,d,w=trajectory.exact(self.y,self.s)
        self.u=x@w
        self.exact=[[Q(int(v),int(r)) for v,r in zip(row,d)] for row in num]
        self.mean=np.array(self.exact,float)
        np.testing.assert_allclose(self.u.mean(0),self.mean,atol=1e-12,rtol=0)
        self.banks=(self.s==self.s.max(1,keepdims=True))
        self.weights=self.banks/self.banks.sum(1,keepdims=True)
        self.money=(self.h[:,:,None]*self.weights).sum(1)
        np.testing.assert_allclose(self.u[:,:,-1],(self.y[:,:,None]*self.weights).sum(1),atol=1e-12,rtol=0)
        # Direct AUC from every mixed comparison. Check independently against F2.
        z=self.s[self.mixed]
        y=self.y[self.mixed]
        mask=(y[:,:,None]&~y[:,None,:])[:,:,:,None]
        delta=z[:,:,None,:]-z[:,None,:,:]
        wins=(mask*((delta>0)+.5*(delta==0))).sum((1,2))
        a=y.sum(1)[:,None]
        self.auc=wins/(a*(t-a))
        np.testing.assert_allclose((a*(a-1)+2*wins)/(t*(t-1)),self.u[self.mixed,:,1],
                                   atol=1e-12,rtol=0)

    def best(self,j,k=-1):
        return first([self.exact[a][k] for a in j],[NAMES[a] for a in j])

    def pair(self,ids):
        return ids[first(self.auc[:,ids].mean(0),[NAMES[i] for i in ids],1.e-12)]

    def selection(self):
        allids=list(range(len(NAMES)))
        ans={name:self.best(allids,k) for name,k in [('two',1),('four',3),('eight',7),('full',-1)]}
        ans['auc']=self.pair(allids)
        ans['human']=first(self.money.mean(0))
        pairs=[]
        for ab in combinations(allids,2):
            pairs.append(dict(field=list(ab),auc=self.pair(ab),full=ab[self.best(ab)]))
        return dict(picks=ans,fields=pairs,system=first(self.y.sum(0),self.machines))

    def disclose(self,ks):
        return dict(n=self.n,t=self.t,models=list(NAMES),indices=list(ks),
                    f1=str(self.exact[0][0]),
                    display=[[round(row[k-1]*10000) for k in ks] for row in self.exact])

    def contrast(self,choice):
        full=self.u[:,:,-1]
        a,b=choice['picks']['full'],choice['picks']['auc']
        mixed=np.mean([full[:,r['full']]-full[:,r['auc']] for r in choice['fields']],axis=0)
        return np.column_stack([full[:,a]-full[:,b],mixed,self.money[:,a]-self.money[:,b]])

    def shape(self):
        return dict(n=self.n,t=self.t,mixed=int(self.mixed.sum()),zero_rate=float(self.y.mean()),
                  groups=len(set(self.groups)),largest=max(Counter(self.groups).values()),
                  occupied=[int(v) for v in np.bincount(self.y.sum(1),minlength=self.t+1)],
                  tied_top=(self.banks.sum(1)>1).sum(0).tolist(),conversation=int(self.convo.sum()))

def load(history):
    # Rebuild from the authenticated release. Never read an assessment value
    # before the history lock, even if invoked from another module by mistake.
    if not history:sealed(HISTORY)
    receipt,by=e.verify()
    result={}
    for lp in LPS:
        machines=e.systems(lp)
        rows=[v for v in by[lp] if v.history==history]
        ids=[v.index for v in rows]
        n=receipt['panels'][lp]['n']
        assert len(machines)==e.WIDTH[lp] and tuple(sorted(machines))==machines
        def numbers(path):return numeric(path,ids,machines,n)
        h=numbers(e.human(lp))
        s=np.stack([numbers(e.metric(lp,k)) for k in NAMES],axis=2)
        docs=[[e.norm(d) for i,d in enumerate(e.lines(e.translation(lp,tag),n)) if i in setids]
              for setids in [set(ids)] for tag in machines]
        assert ids==sorted(ids)
        dup=np.array([plurality(x) for x in zip(*docs,strict=True)])
        result[lp]=Panel(lp,np.array([v.component for v in rows]),
                         np.array([v.domain=='conversation' for v in rows]),machines,h,s,dup)
    assert sum(m.n for m in result.values())==(2546 if history else 1958)
    return result

def columns(t):
    # Deterministic choice from width alone. Numeric recovery coefficients
    # are proposals. The score of a proposal uses the checked rational dual.
    candidates={}
    for a,b in combinations(range(3,t+1),2):
        design=short_table.design(t,[2,a,b],digits=2,grid=False)
        candidates[a,b]=max(Q(q['certificate']) for q in design['predictors'])
    k=min(candidates,key=lambda v:(round(candidates[v],9),v))
    return dict(design=[2,*k],powers=[2,4,8],even=[2,(t+2)//2,t],
                end=[2,4,t],pair=[2]),str(candidates[k])

def history(panels):
    rows={}
    labels=sorted(set(g for p in panels.values() for g in p.groups))
    q=np.zeros((len(labels),3))
    for lp,p in panels.items():
        z=p.selection()
        diff=p.contrast(z)
        ids=np.searchsorted(labels,p.groups)
        np.add.at(q,ids,(diff-diff.mean(0))/(p.n*len(panels)))
        tables,worst=columns(p.t)
        rows[lp]=dict(**z,stats=p.shape(),calls=int(p.mixed.sum())*p.t*len(NAMES),
            forecast=diff.mean(0).tolist(),auc=p.auc.mean(0).tolist(),
            full=p.mean[:,-1].tolist(),columns=tables,design_error=worst)
    return dict(directions=rows,groups=len(q),mde=(2.8*np.sqrt((q*q).sum(0)*len(q)/195)).tolist(),
                forecast=np.mean([v['forecast'] for v in rows.values()],axis=0).tolist())

def reports(panels,history,base):
    # A reporting rule receives one table at a time and no other outcomes.
    rows={}
    for lp,p in panels.items():
        rows[lp]={}
        for k in RULES:
            table=p.disclose(history['directions'][lp]['columns'][k])
            proof=reader.interval(table)
            v=reader.decisions(table,proof)
            path=base/f'{lp}_{k}.json'
            assert not path.exists()
            save(path,proof)
            rows[lp][k]=dict(table=table,proof=e.sha(path),picks=[q['choice'] for q in v['chosen']],
                             linear=v['linear']['choices'],log=v['log']['choices'])
    return dict(directions=rows)

def run(stage):
    path=Path(os.environ['RANK_PRIVATE'])
    dest=dict(history=HISTORY,reports=REPORTS,assess=ASSESS)[stage]
    assert __debug__ and not dest.exists() and not (path/dest.name).exists()
    state=pins(stage)
    if stage=='history':
        args=history(load(True))
        assert args['groups']==201
    else:
        first_lock=sealed(HISTORY)
        if stage=='reports':
            args=reports(load(False),first_lock,path)
        else:
            second_lock=sealed(REPORTS)
            from rank2.opponent_assess import assess
            args=assess(load(False),first_lock,second_lock,e.MT/second_lock['job'])
    assert state==pins(stage)
    save(path/dest.name,dict(stage=stage,pins=state,job=os.environ['SLURM_JOB_ID'],
                             seed=SEED,draws=DRAWS,**args))
    print('PASS',dest.name,e.sha(path/dest.name))
if __name__=='__main__':run(sys.argv[1])

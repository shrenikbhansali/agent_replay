"""Compose changes to a frozen menu, and audit whether their measurements suffice."""
from pathlib import Path
import os,sys,json
import numpy as np
from scipy.optimize import linprog
from scipy import sparse
from rank2.expansion import (order,token,grade,ROOT,DIR,SOURCES,read,LOCK,TARGET,DRAWS,SEED,SEAL,AUX,
    PRIMARY,CLEAN,EXPOSED,Shared,sha,save,aux_grades,proof,obtain,pins)
from rank2.identity_assess import strata,info
from rank2.identity_aux import Extended,read_tables,compare,restrict
PLAN=ROOT/'prereg/rank2_coalition_v1.md'
HASH='8486d145dff865e56b3de969589d854ebb7d454b02fd4bd2783864e68394e1f4'
COMMIT=ROOT/'prereg/rank2_coalition_forecast.json'
EPS=1.e-10
POLICIES=['All','Strict','Weak','Step']

class Menu:
    def __init__(self,d,seq,j):
        self.d=d;self.seq=seq;self.w=d.w
        self.x=d.scores[:,seq,j]
        n,t=self.x.shape
        self.base=self.x[:,:4].argmax(1)
        self.m=t-4
        self.r=np.arange(n)
        self.mask=self.x[:,4:]>self.x[self.r,self.base,None]
        if d.y is not None:
            self.y=d.y[:,seq]
            self.start=self.y[self.r,self.base]
            self.delta=(self.y[:,4:]-self.start[:,None])*self.mask
    def act(self,keep):
        assert len(keep)==self.m
        score=self.x.copy()
        score[:,4:]=np.where(keep,score[:,4:],-np.inf)
        return score.argmax(1)
    def labels(self,keep):
        return self.y[self.r,self.act(keep)]
    def screens(self):
        g=self.w@self.delta
        take=np.zeros(self.m,bool)
        cur=self.start.copy()
        for i in range(self.m):
            take[i]=True
            trial=self.labels(take)
            if self.w@(trial-cur)>EPS:
                cur=trial
            else:take[i]=False
        return dict(All=np.ones(self.m,bool),Strict=g>EPS,Weak=g>=-EPS,Step=take)
    def plan(self,keep):
        u=self.act(keep)
        better=self.mask&keep
        multi=better.sum(1)
        assert np.array_equal(u>=4,multi>0)
        return dict(admit=np.flatnonzero(keep).tolist(),action=token(self.seq[u]),
                    changed=int((multi>0).sum()),overlap=int((multi>1).sum()),
                    joint_cost=int(2*(multi>0).sum()),separate_cost=int((multi>0).sum()+multi.sum()))
    def split(self,keep):
        u=self.act(keep)
        joint=(u[:,None]-4==np.arange(self.m))&keep
        shadow=(self.mask&keep)&~joint
        assert not np.any(joint&~self.mask)
        x=self.delta*keep
        g=self.w@x
        vs=self.y[self.r,u]-self.start
        assert np.max(abs((joint*x).sum(1)-vs))<EPS
        gain=np.maximum(x,0)
        harm=np.maximum(-x,0)
        selected_gain=(joint*gain).sum(1)
        selected_loss=(joint*harm).sum(1)
        hidden_gain=(shadow*gain).sum(1)
        hidden_loss=(shadow*harm).sum(1)
        assert abs(x.sum(1)-vs-hidden_gain+hidden_loss).max()<EPS
        n=max(1,int(sum(keep)))
        columns=dict(Joint=vs,Single=x.sum(1)/n,Sum=x.sum(1),MaskedGain=hidden_gain,
                     MaskedLoss=hidden_loss,RetainedGain=selected_gain,RetainedLoss=selected_loss,
                     LostGain=hidden_gain*(self.y[self.r,u]==0),Redundant=hidden_gain*(self.y[self.r,u]==1),
                     Return=self.y[self.r,u])
        if np.isin(self.y,[0,1]).all():
            assert np.allclose(columns['LostGain']+columns['Redundant'],hidden_gain)
        return columns,dict(individual=g.tolist(),joint=float(self.w@vs),
            mean=float(g.sum()/n),minimum=float(g[keep].min()) if keep.any() else 0.,
            passing_loss=bool(keep.any() and g[keep].min()>=-EPS and self.w@vs < -EPS),
            counts=[int(((g>EPS)&keep).sum()),int(((abs(g)<=EPS)&keep).sum()),int(((g< -EPS)&keep).sum())],
            **self.plan(keep)),shadow,joint

def calibrated_bounds(w,mask,joint,g):
    """Exact common-base LP for real grades in [0,1], given singleton net effects.

    Variables b_i for the baseline grade and v_j for the challenger's
    weighted grade where it wins jointly. The masked part has capacity a_j.
    """
    n,m=mask.shape
    a=w@(mask&~joint)
    q=w@joint
    xy=sparse.csr_matrix(mask.T*w)
    A=sparse.hstack([-xy,sparse.eye(m)],format='csr')
    mat=sparse.vstack((A,-A))
    rhs=np.r_[g,a-g]
    obj=np.r_[-w*joint.sum(1),np.ones(m)]
    box=np.column_stack([np.zeros(n+m),np.r_[np.ones(n),q]])
    def optimize(sign):
        r=linprog(obj*sign,A_ub=mat,b_ub=rhs,bounds=box,method='highs-ds',
           options={'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
        assert r.success
        z=r.x
        assert max(mat@z-rhs)<1.e-7
        hidden=g+xy@z[:n]-z[n:]
        assert min(hidden)>-1.e-7 and max(hidden-a)<1.e-7
        dual=r.ineqlin.marginals
        lower=r.lower.marginals;upper=r.upper.marginals
        assert max(max(dual),max(-lower),max(upper))<1.e-7
        assert np.max(abs(mat.T@dual+lower+upper-obj*sign))<1.e-7
        assert abs(rhs@dual+box[:,1]@upper-r.fun)<1.e-7
        return float(sign*r.fun)
    return [optimize(1),optimize(-1)]

def bounds(m,keep,s,shadow,joint):
    w=m.w;b=m.start;g=np.array(s['individual']);x=m.delta*keep
    observed=s['joint']
    v=w@joint;a=w@shadow
    naive=[np.maximum(g-a,-v).sum(),np.minimum(g+a,v).sum()]
    plus=w@np.maximum(x,0);minus=w@np.maximum(-x,0)
    # Each masked state can spend at most one unit on positive OR negative changes.
    split=[np.maximum(g-np.minimum(a,plus),-v).sum(),
           np.minimum(g+np.minimum(a,minus),v).sum()]
    B=(w*b)@joint
    C=(w*b)@shadow
    total=B+C+g
    fixed=[np.maximum(total-a,0).sum()-B.sum(),np.minimum(total,v).sum()-B.sum()]
    extended=[(np.maximum(plus-(a-C),0)-np.minimum(minus,B)).sum(),
              (np.minimum(plus,v-B)-np.maximum(minus-C,0)).sum()]
    opt=calibrated_bounds(w,shadow|joint,joint,g)
    out=dict(elementary=naive,individual_signs=split,known_base=fixed,
             known_base_signs=extended,common_base=opt)
    for z in out.values():assert z[0]-1.e-7<=observed<=z[1]+1.e-7
    for lo,hi in [(naive,opt),(naive,split),(opt,fixed),(fixed,extended),(split,extended)]:
        assert lo[0]<=hi[0]+1.e-7 and hi[1]<=lo[1]+1.e-7
    return {k:list(map(float,p)) for k,p in out.items()}

def prepare(a,b,lock):
    seq=order(a)
    j=lock['choices']['Pair']
    assert a.desc()==lock['history'] and dict(b.desc(),labels=None)==lock['future']
    u,v=Menu(a,seq,j),Menu(b,seq,j)
    sets=u.screens()
    plans={k:dict(historical=u.split(keep)[1],future=v.plan(keep)) for k,keep in sets.items()}
    assert plans['Step']['historical']['joint']>=-EPS
    return dict(judge=j,order=seq.tolist(),task=a.task,plans=plans)

def evaluate(a,b,lock,rec,view):
    compare(rec,prepare(a,b,lock))
    v=Menu(b,order(a),rec['judge'])
    cases={};totals={}
    for k in POLICIES:
        keep=np.isin(np.arange(v.m),rec['plans'][k]['future']['admit'])
        col,s,shadow,joint=v.split(keep)
        assert v.plan(keep)==rec['plans'][k]['future']
        cases[k]=dict(**s,bounds=bounds(v,keep,s,shadow,joint))
        if k=='All':base=col['Joint']
        col['vsFull']=col['Joint']-base
        for n,p in col.items():totals[k+'/'+n]=p
    values=view.reduce(100*np.column_stack(list(totals.values())))
    return dict(task=a.task,units=cases,names=list(totals),estimate=values.value,draw=values.draw,screen=rec)

def summary(parts,amount):
    v=np.array(list(amount.values()),float);v/=v.sum()
    selected=[parts[k] for k in amount]
    names=selected[0]['names']
    assert all(r['names']==names for r in selected)
    def avg(k):return sum(p*r[k] for p,r in zip(v,selected))
    value=avg('estimate');draw=avg('draw')
    outcomes={k:info(value[j],draw[:,j]) for j,k in enumerate(names)}
    x={}
    for key in POLICIES:
        cases=[p['units'][key] for p in selected]
        total=lambda metric:sum(z[metric] for z in cases)
        joint=lambda n:outcomes[key+'/'+n]['estimate']
        assert abs(joint('Joint')-joint('Sum')+joint('MaskedGain')-joint('MaskedLoss'))<1.e-8
        x[key]=dict(candidates=sum(len(c['admit']) for c in cases),joint_cost=total('joint_cost'),
              separate_cost=total('separate_cost'),changed=total('changed'),overlap=total('overlap'),
              passing_loss=sum(z['passing_loss'] for z in cases),
              average_passing_loss=sum(z['mean']>=-EPS and z['joint']< -EPS for z in cases),
              assessment_bounds={k:(100*(v@np.array([c['bounds'][k] for c in cases]))).tolist()
                                 for k in cases[0]['bounds']},
              widths={k:float(100*v@np.array([np.ptp(c['bounds'][k]) for c in cases]))
                      for k in cases[0]['bounds']})
    return dict(statistics=outcomes,admission=x)

def record(cases,targets,phase,meta):
    rows={k:dict(task=x['task'],details=x['units'],screen=x['screen'],**summary(cases,{k:1.})) for k,x in cases.items()}
    out=dict(panels=rows,summary={k:summary(cases,y) for k,y in targets.items()},
          job=os.environ['SLURM_JOB_ID'],code=sha(Path(__file__)),plan=sha(PLAN),inputs=meta,seed=SEED,draws=DRAWS)
    save(Path(os.environ['RANK_PRIVATE'])/f'coalition_{phase}.json',out)
    print('PASS',phase,len(rows))

def dev():
    base=Shared()
    cases={}
    for src in SOURCES:
        z=json.loads(LOCK[src].read_text())['panels']
        for k,(a,b) in sorted(read(src,True).items()):
            cases[k]=evaluate(a,b,z[k],prepare(a,b,z[k]),base.view(b,b.w))
            print('calculated',k,flush=True)
    record(cases,strata(cases),'development',dict(verified=sha(TARGET)))

def forecast():
    assert json.loads(SEAL.read_text())['pins']==pins()
    cases,systems,_=read_tables(aux_grades())
    z=json.loads(AUX.read_text())['panels']
    result={}
    for k in PRIMARY+EXPOSED:
        a,b=cases[k]
        assert b.y is None
        result[k]=prepare(restrict(a,systems),restrict(b,systems),z[a.name])
        ex=json.loads(SEAL.read_text())['forecast'][k]
        assert all(result[k][key]==ex[key] for key in ['order','judge'])
    return dict(code=sha(Path(__file__)),lock=sha(SEAL),plan=HASH,forecast=result,sealed=True)

def assess():
    lock=json.loads(COMMIT.read_text());lock.pop('job')
    compare(lock,forecast())
    ex=json.loads(SEAL.read_text());ex.pop('job')
    compare(ex,obtain())
    z=json.loads(AUX.read_text())['panels']
    pairs,systems,_=read_tables(aux_grades(),z)
    v=proof()
    path=ROOT/'.bench/rank2'/v['job']/'components.json'
    assert sha(path)==v['groups']
    key=np.array(json.loads(path.read_text())[1])
    base=Extended(key,[b for a,b in pairs.values()],DRAWS,SEED)
    cases={}
    for k,r in lock['forecast'].items():
        a,b=(restrict(d,systems) for d in pairs[k])
        cases[k]=evaluate(a,b,z[a.name],r,base.view(b,b.w))
    record(cases,dict(five=dict.fromkeys(PRIMARY,1.),three=dict.fromkeys(CLEAN,1.)),
           'assessment',dict(lock=sha(COMMIT),expansion=sha(SEAL)))

def tests():
    from types import SimpleNamespace
    from itertools import combinations
    rng=np.random.default_rng(2393)
    total=0
    for binary in [False,True]:
        for t in [6,8,13]:
            for n in [4,17]:
                y=rng.integers(0,2,(n,t)).astype(float) if binary else rng.uniform(size=(n,t))
                d=SimpleNamespace(y=y,w=rng.dirichlet(np.ones(n)),scores=rng.integers(0,5,(n,t,1)).astype(float))
                m=Menu(d,rng.permutation(t),0)
                for keep in m.screens().values():
                    c,s,shadow,joint=m.split(keep)
                    bounds(m,keep,s,shadow,joint)
                    total+=1
    # Sharp construction. Baseline and every committee through k tested.
    for num in [2,4,7]:
        for k in range(1,num+1):
            good=1.-k/num
            n=2*num
            w=np.repeat([good/num,(1.-good)/num],num)
            x=np.zeros((n,4+num))
            y=np.zeros_like(x)
            y[:num,:4]=1
            x[:num,4:]=np.eye(num)
            x[num:,4:]=1.+np.eye(num)
            y[num:,4:]=1.-np.eye(num)
            m=Menu(SimpleNamespace(w=w,y=y,scores=x[:,:,None]),np.arange(4+num),0)
            for r in range(1,k+1):
                for sub in combinations(range(num),r):
                    assert abs(w@(m.labels(np.isin(np.arange(num),sub))-m.start)-(k-r)/num)<EPS
            assert abs(w@(m.labels(np.ones(num,bool))-m.start)+good)<EPS
    from rank2.identity_data import Table
    from rank2.identity_fit import decision
    from rank2.mt_inference import Resampling
    from dataclasses import replace
    import tempfile
    assert len(SOURCES)==3
    n=23
    def one(side):
        ids=np.array([f'{side}_{i}' for i in range(n)])
        return Table('test','w26',list('ABCDEFGHIJ'),list('abc'),ids,ids,
          rng.integers(0,5,(n,10,3)).astype(float),rng.integers(0,2,(n,10)).astype(float))
    a,b=one('past'),one('new');future=replace(b,y=None)
    lock=decision(a,future)
    v=Resampling({'key':b},draws=400,seed=237).view(b,b.w)
    r=evaluate(a,b,lock,prepare(a,future,lock),v)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(RANK_PRIVATE=tmp,SLURM_JOB_ID='synthetic')
        record({'key':r},{'all':{'key':1.}},'test',{})
        z=json.loads((Path(tmp)/'coalition_test.json').read_text())
        assert z['panels']['key']['statistics']==z['summary']['all']['statistics']
    print('PASS',total,'bounds and 13 sharp examples')
if __name__=='__main__':
    assert sha(PLAN)==HASH and len(sys.argv)==2 and __debug__
    phase=sys.argv[1]
    if phase=='lock':
        result=forecast()
        save(Path(os.environ['RANK_PRIVATE'])/COMMIT.name,dict(job=os.environ['SLURM_JOB_ID'],**result))
        print('PASS',len(result['forecast']))
    else:{'development':dev,'assessment':assess,'test':tests}[phase]()

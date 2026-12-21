"""Induce a native search program from first visits of successful trajectories."""
from observe436 import (ROOT,HERE,PUB,BOOT,VOC,SEED,Task,li,T,L,ghash,read,write,sha,np,
                        bootstrap,exposures,summary,prior,NS)
from skill_search import rank,shuffled,norm,raw_prior
from train436 import inputs,label
import sys,json,os
from pathlib import Path
JOBS={'1':'7811102','7':'7811054'}
def place(s):return HERE/f'plan{s}.json'
def source(s):return ROOT/'runs'/(label(s)+'_'+JOBS[s])
def verify(s):
    from train436 import corpus
    a,b,txt,selected=corpus(s)
    d=source(s)
    assert read(d/'args.json')==vars(a)
    signatures={x.name:sha(x)for x in inputs(s)}
    assert read(d/'hashes.json')==signatures
    assert all(sha(d/'code'/f)==sig for f,sig in signatures.items())
    z=read(d/'complete.json')
    assert z['job']==JOBS[s]and z['approved']==summary(b)
    assert z['labels']==ghash(json.dumps(selected))
    assert z['loss']==sha(d/'loss.json')and len(read(d/'loss.json'))==z['steps']==a.steps==48
    assert z['counts']['steps']==a.steps
    assert z['start']==sha(d/'zero.npy')and z['grid']==sha(d/'grid.npy')and z['weights']==sha(d/'adapter/adapter_model.safetensors')
    base=np.load(d/'zero.npy');fresh=np.load(d/'grid.npy')
    gap=np.max(abs(base-raw_prior(a.agent)))
    assert base.shape==fresh.shape==(3,T,L)and gap<.25 and float(gap)==z['gap']
    assert np.isfinite(fresh).all()
    return fresh.mean(0).astype('float64'),z
def counts(t):
    return np.bincount(t.types,minlength=L).astype(float)
def destination(t):
    end=t.initial.split('Your task is to: ')[1].lower().strip().strip('.').split()[-1]
    return np.arange(L)==li.get(end,-1)
def pool(b):
    n=len(b.log)
    pos=np.zeros((n,T,L),dtype=float)
    seen,cost=np.zeros((2,n,L))
    hist=[]
    for j,(ep,charges)in enumerate(zip(b.log,b.cost)):
        hist.append(counts(ep.task))
        for v,c in zip(ep.trace,charges,strict=True):
            pos[j,list(v.visible),v.loc]+=1
            seen[j,v.loc]+=1;cost[j,v.loc]+=c
    assert (pos<=seen[:,None,:]).all() and (seen<=cost).all()
    hist=np.stack(hist)
    return NS(pos=pos,seen=seen,cost=cost,hist=hist,n=n,hit=pos.sum(0),paid=cost.sum(0),
              visits=seen.sum(0),items=pos.sum(1))
def model_state(s,grid):
    u=norm(prior('olmo'+s));v=norm(grid)
    return NS(base=u,fresh=v,diff=v-u)
def query(mem,t,omit=None):
    # Similarity uses only the location type histogram in each public description.
    x=counts(t)
    rel=(np.minimum(x,mem.hist).sum(1)/np.maximum(x,mem.hist).sum(1))**4
    if omit is not None:rel[omit]=0.
    w=np.ones(mem.n) if omit is None else (np.arange(mem.n)!=omit).astype(float)
    seen=w@mem.seen;paid=w@mem.cost
    hit=mem.hit if omit is None else mem.hit-mem.pos[omit]
    density=(hit.sum(0)+1)/(seen+1)
    inspect=(paid+1.5)/(seen+1)
    near=rel@mem.seen
    similar_cost=(rel@mem.cost+3*inspect)/(near+3)
    similar_density=(rel@mem.items+3*density)/(near+3)
    return NS(x=x,dest=destination(t).astype(float),rel=rel,seen=seen,hit=hit,density=density,
              inspect=inspect,near=near,local_cost=similar_cost,local_density=similar_density)
def table(m,mem,j,g):
    # Each column is one location type. Object counts include incidental discoveries.
    h=j.hit[g]
    priorp=(1+h.sum())/(12+j.seen.sum())
    p=(h+8*priorp)/(j.seen+8)
    matched=(j.rel@mem.pos[:,g,:]+3*p)/(j.near+3)
    return dict(tuned=m.fresh[g],base=m.base[g],change=m.diff[g],hit=p,
                rate=p/j.inspect,density=j.density,cost=j.inspect,coverage=j.seen,
                objects_per_command=j.density/j.inspect,matched=matched,local_rate=matched/j.local_cost,
                local_cost=j.local_cost,local_density=j.local_density,local_per_command=j.local_density/j.local_cost,
                local_support=j.near,frequency=j.x,destination=j.dest)
def examples(b,m,mem):
    q={};seen={};p=[];n=[]
    for g,i,j,k,_,_ in b.pairs:
        if k not in q:q[k]=query(mem,b.log[k].task,k)
        if (k,g)not in seen:seen[k,g]=table(m,mem,q[k],g)
        z=seen[k,g];p.append([v[i]for v in z.values()]);n.append([v[j]for v in z.values()])
    return list(z),np.array(p),np.array(n)
def compile_program(names,p,n):
    # One-sided thresholds plus signed coefficients include tests in either direction.
    vals=np.vstack([p,n])
    keys=[];cols=[]
    for j,name in enumerate(names):
        thresholds=np.unique(np.quantile(vals[:,j],np.arange(1,32)/32))
        for h in thresholds:
            test=(p[:,j]>h).astype(float)-(n[:,j]>h).astype(float)
            if not test.any():continue
            keys.append((name,float(h)));cols.append(test)
    X=np.stack(cols,axis=0);XX=X**2
    assert names[0]=='tuned'
    model=dict(init=names[0],scale=.5,rules=[])
    score=(p[:,0]-n[:,0])*model['scale']
    loss=[float(np.logaddexp(0,-score).mean())]
    for _ in range(48):
        g=1/(1+np.exp(score))
        jump=X@g;hess=XX@(g*(1-g))+4
        change=np.clip(.5*jump/hess,-1,1)
        predicted=change*(jump-.5*change*hess)
        k=predicted.argmax()
        if predicted[k]<1.e-10:break
        key,h=keys[k]
        model['rules'].append(dict(feature=key,above=h,add=float(change[k])))
        score+=change[k]*X[k]
        loss.append(float(np.logaddexp(0,-score).mean()))
    direct=lambda a:evaluate(model,dict(zip(names,a.T)))
    assert np.allclose(direct(p)-direct(n),score)
    return model,loss
def evaluate(model,z):
    x=model['scale']*z[model['init']]
    for r in model['rules']:x=x+r['add']*(z[r['feature']]>r['above'])
    return x
def busy(mem):
    return np.tile((mem.hit.sum(0)+1)/(mem.visits+1),(T,1))
def stamp(s):
    return dict(program=sha(ROOT/'src'/'program436.py'),train=sha(source(s)/'complete.json'),
                public=sha(PUB),lessons=sha(BOOT))
def make(s,smoke=False):
    q,wins=bootstrap()
    b=exposures(q,wins);mem=pool(b)
    new,z=(prior('olmo'+s),{}) if smoke else verify(s)
    m=model_state(s,new)
    names,p,n=examples(b,m,mem)
    model,loss=compile_program(names,p,n)
    assert loss[-1]<loss[0]
    print('program',s,'smoke'if smoke else 'trained',len(model['rules']),round(loss[0],6),round(loss[-1],6),
          sorted(set(r['feature']for r in model['rules'])),flush=True)
    byroom={};orders={};first=np.zeros((3,3))
    model=readmem(json.dumps(model))
    original=prior('olmo7');dense=busy(mem)
    for u in q['trial']+q['dev']:
        t=Task.parse(q['text'][u])
        key=(tuple(sorted(t.types)),tuple(destination(t)))
        if key not in byroom:byroom[key]=query(mem,t)
        f=table(m,mem,byroom[key],t.ix);scores=evaluate(model,f)
        seq=sorted(shuffled(t,SEED),key=lambda j:-scores[t.types[j]])
        assert sorted(seq)==list(range(len(t.types))) and np.isfinite(scores).all()
        a=[v[0]for v in (rank(t,original,SEED),seq,rank(t,dense,SEED))]
        first+=np.equal.outer(a,a)
        orders[u]=seq
    print('identical first',first.astype(int).tolist(),flush=True)
    if smoke:
        for k in [0,len(b.log)//2,len(b.log)-1]:
            t=b.log[k].task;by=query(mem,t,k)
            assert np.array_equal(by.hit,mem.pos[np.arange(mem.n)!=k].sum(0))
        return
    data=dict(marks=stamp(s),model=model,loss=loss,order=orders)
    print('frozen',s,len(orders),write(place(s),data),flush=True)
def readmem(text):return json.loads(text)
def policies(s='7'):
    q,wins=bootstrap()
    record=read(place(s))
    assert stamp(s)==record['marks']
    d=source(s)
    assert sha(d/'grid.npy')==read(d/'complete.json')['grid']
    new=np.load(d/'grid.npy').mean(0).astype('float64')
    b=exposures(q,wins);mem=pool(b)
    return NS(q=q,new=new,dense=busy(mem),original=prior('olmo7'),mem=mem,
              m=model_state(s,new),model=record['model'],order=record['order'],s=s)
if __name__=='__main__':
    os.umask(0o077);make(sys.argv[1],len(sys.argv)>2 and sys.argv[2]=='smoke')

"""Transfer an issued scoring program and a signed store across public catalogues, without fitting either there."""
from collections import Counter
from types import SimpleNamespace
import numpy as np,argparse,time
from live_data import (sha,read,AREACODES,boards,scores,ROOT,OUT,references,label,unpack,pack,codes,files,start)
from live_policy import restore,rulebook
from archive_fit import similarity
from archive_graph import score,summarize,checks
from agent_signals import represent
from graph_engine import defs
from graph_store import lexical
from graph_tasks import normalize
from compiled_rules import words,stem
from api_bank import completed,verify
from api_report import save
def load_issued(a,stage=3):
    d=completed(label(a))
    meta=read(d/'done.json')
    assert meta['name']==label(a)and label(SimpleNamespace(**read(d/'args.json')))==label(a)
    hh=verify(d,['lmcore.py']+[k.name for k in codes() if k.suffix=='.py'])
    assert all(sha(k)==sha(d/'code'/k.name)==hh[k.name]for k in codes())
    path=d/f'stage{stage}.json'
    assert meta['stages'][stage]==sha(path)
    data=read(path)
    return restore(d,stage,data['state'])
def vector(key,tools):
    v=Counter()
    x=tools[key]
    for weight,tokens in ((2.,words(key)),(.5,words(x['desc'])[:50])):
        for s in set(tokens):v['tok.'+stem(s)]+=weight
    for field in ('inputs','outputs'):
        for s in x[field]:v[field+'.'+s]+=2.
    return v
def mapping(source,target,bridge=True):
    a,b=defs(source),defs(target)
    source_names=sorted(a);target_names=sorted(b)
    q=[vector(k,d)for d in (a,b)for k in sorted(d)]
    keys=sorted(set().union(*(r.keys()for r in q)))
    y=np.array([[r[k]for k in keys]for r in q],float)
    y/=np.maximum(1.e-12,np.linalg.norm(y,axis=1,keepdims=True))
    n=len(source_names)
    w=(y[n:]@y[:n].T)**2
    w/=np.maximum(1.e-12,w.sum(axis=1,keepdims=True))
    if not bridge:w*=0
    for i,v in enumerate(target_names):
        if v in a:
            w[i,:]=0.
            w[i,source_names.index(v)]=1.
    assert np.min(w)>=0 and np.max(np.linalg.norm(w,axis=1))<=1.+1.e-9 and np.max(w.sum(axis=1))<=1.+1.e-9
    return w
def transport(store,w):
    """Act on the node and edge blocks separately. Diagonal and link positions cannot exchange votes."""
    n=w.shape[1];m=w.shape[0]
    old=store.reshape(len(store),n,n)
    mask=np.arange(n)
    diag=old[:,mask,mask]
    links=old.copy()
    links[:,mask,mask]=0
    shifted=(w@links)@w.T
    shifted[:,np.arange(m),np.arange(m)]=diag@w.T
    return shifted.reshape(len(store),-1)
def check():
    rng=np.random.default_rng(287)
    for a,b in [('m','h'),('h','m')]:
        source,target=AREACODES[a],AREACODES[b]
        w=mapping(source,target);n=w.shape[1]
        eye=mapping(source,source);assert np.array_equal(eye,np.eye(n))
        c=rng.normal(size=(5,n*n))
        assert np.allclose(c,transport(c,eye))
        rows=transport(c,w)
        for i in range(len(w)):
            for j in range(len(w)):
                if i==j:
                    test=np.diag(w[i])
                else:
                    test=np.outer(w[i],w[j]);np.fill_diagonal(test,0)
                assert (test**2).sum()<=1.+1e-8 and np.allclose(rows[:,i*len(w)+j],c@test.ravel())
        print('verified',source,target,w.shape,flush=True)
def split_arrays(a):
    area=AREACODES[a]
    return boards(area,'stream'),boards(area,'dev')
def cross(m,a,practice='off',serve='both',tag='a',seed=286,tier='primary',other=None):
    b={'h':'m','m':'h'}[a]
    origin,target=AREACODES[a],AREACODES[b]
    name=f'swap287_{m}_{a}_{practice}_{serve}_{seed}_{tag}_{tier}'
    tic=time.monotonic()
    stream,_=split_arrays(a)
    _,dev=split_arrays(b);sd=sorted(defs(origin));dt=sorted(defs(target))
    expected=dict(model=m,area=a,practice=practice,serve=serve,tag=tag,seed=seed)
    source=SimpleNamespace(**expected)
    cards={u:rulebook(v,target)for u,v in dev.items()}
    prior=scores(m,target)
    prior={u:prior['dev',u]for u in dev}
    stat=[];cases=[]
    keys=list(dev)
    y=references(target,'dev',dev)
    labels=checks(dev,y);qs={normalize(b.q)for b in stream.values()}
    for s in labels:
        u=s['uid']
        same=normalize(dev[u].q)in qs
        common=sum(dev[u].menu[i]in sd for i,_ in y[u]['nodes'])
        s.update(duplicate=int(same),shared=common,external=int(not same and common==0))
    fresh=np.array([v['external']for v in labels],bool)
    assert min(fresh.sum(),len(fresh)-fresh.sum())>0
    w=mapping(origin,target);ws=mapping(origin,target,False)
    shuffled=w[:,np.random.default_rng(287).permutation(len(sd))]
    def record(layer,policy,vals):
        info=dict(**expected,target=b,neural=layer,arm=policy)
        results=score(dev,y,vals)
        cases.extend(dict(**info,**label,**z)for label,z in zip(labels,results))
        for kind,mask in [('all',np.ones(len(fresh),bool)),('external',fresh)]:
            r=[v for v,t in zip(results,mask)if t]
            stats=summarize(r)
            stat.append(dict(**info,subset=kind,n=len(r),**stats))
            if kind=='all':
                print(m,a,b,layer,policy,*[round(stats[k],4)for k in ('joint','first','nodes','path','solved')],round(time.monotonic()-tic,2),flush=True)
    def transfer(s,raw,what):
        assert all(u in stream for u in s.keys)and not np.count_nonzero(s.shared)
        attach={u:raw[u]+cards[u].emit(s.program)for u in dev}
        q=represent([stream[u].q for u in s.keys],[dev[u].q for u in keys])
        k=(q[1]@q[0].T).toarray()
        def shift(values,move,r=k):
            vote=transport(r@s.records,move)
            return {u:values[u]+row[dev[u].ids]for u,row in zip(dev,vote)}
        yield 'code',attach
        if what=='code':return
        yield 'bridge',shift(attach,w)
        yield 'exact',shift(attach,ws)
        yield 'shuffle',shift(attach,w,k[:,np.random.default_rng(287).permutation(len(s.keys))])
        yield 'permute',shift(attach,shuffled)
        yield 'memory',shift(raw,w)
    sys=load_issued(source)
    if tier=='primary':
        record('prior','mixed',start(target,dev,prior))
        record('zero','lexical',{u:lexical(v,target)for u,v in dev.items()})
        for p,raw in [('prior',prior),('zero',{u:np.zeros_like(v)for u,v in prior.items()})]:
            record(p,'none',raw)
            for what,values in transfer(sys,raw,'all'):record(p,what,values)
        targetstream,_=split_arrays(b)
        local=load_issued(SimpleNamespace(model=m,area=b,practice='off',serve='both',tag='a',seed=286))
        record('prior','local',local.scores({**targetstream,**dev},cards,dev,prior))
        other_model='olmo7'if m=='olmo1'else'olmo1'
        otherprior=scores(other_model,target)
        otherprior={u:otherprior['dev',u]for u in dev}
        record('swap','none',otherprior)
        for what,values in transfer(sys,otherprior,'all'):record('swap',what,values)
        for t in range(3):
            x=load_issued(source,t)
            for what,values in transfer(x,prior,'code'):record('prior',f'stage{t+1}',values)
    else:
        assert tier=='weights'and other
        adapter=other(source,b,dev)
        for layer,raw in [('prior',prior),('adapter',adapter)]:
            record(layer,'none',raw)
            for what,values in transfer(sys,raw,'all'):record(layer,what,values)
    save(OUT/(name+'_summary.csv'),stat)
    save(OUT/(name+'_cases.csv'),cases)
    print('validated',name,len(stat),len(cases),fresh.sum(),round(time.monotonic()-tic,1),flush=True)
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('sizes')
    q.add_argument('areas')
    p=q.parse_args()
    check()
    for m in p.sizes:
        for a in p.areas:cross('olmo'+m,a)

"""335. The full menu of tools, typed links, rule clauses, and feasible node choices. No answers."""
import agent_signals
from graph_engine import ROOT,OUT,boards,AREACODES,checked,paths
from graphbasis import record,parts,code
from graph_store import centers,lexical
from graph_tasks import normalize
from bridge_fit import similarity
from compiled_rules import rulebook
from shop_world import sha,write,read
import numpy as np,sys,time,itertools,os
from pathlib import Path
from functools import lru_cache
def files():return code()+[ROOT/'src'/f for f in ['structinputs.py','graph_store.py','compiled_rules.py','bridge_fit.py','graph_baseline.py']]+[ROOT/'notes'/'335_structured_pre.md']
def stem(a):return OUT/('many335_'+a)
@lru_cache(maxsize=16)
def menus(n):
    return np.asarray(list(itertools.combinations(range(n+4),n)),np.int64)
def connected(b):
    x=menus(b.n)
    # Undirected connectivity is necessary and sufficient for the directed-edge tree grammar.
    v=(b.valid|b.valid.T)[x[:,:,None],x[:,None,:]]
    seen=np.zeros(x.shape,bool)
    seen[:,0]=True
    for _ in range(b.n-1):seen|=(v&seen[:,None,:]).any(2)
    return seen.all(1)
def collect(a):
    tic=time.monotonic()
    area=AREACODES[a];tr=boards(area,'stream');dv=boards(area,'dev')
    allb={**tr,**dv}
    assert not set(tr)&set(dv)
    folders=paths(area)
    path=stem(a)
    assert not path.with_suffix('.json').exists()
    ids=[];node=[];arc=[];base=[];mask=[];row=[];length=[];first=[]
    names=next(iter(allb.values())).names
    slot=0;channels=None;D=dict()
    for j,(u,b)in enumerate(allb.items()):
        r=rulebook(b,area)
        sig=r.nk,r.ek
        if channels is None:channels=sig
        assert channels==sig and b.names==names
        size=len(b.menu)
        ok=np.eye(size,dtype=bool)
        e=b.valid&(~ok)
        node.append(r.nodes);arc.append(r.edges[e])
        c=connected(b);assert c.any()
        mask.append(c)
        first.append(lexical(b,area).ravel())
        block=np.zeros((size,size),np.int8)
        block[ok]=1;block[e]=2
        length.append(b.n);row.append(block.ravel());ids.append(b.ids.ravel())
        if (j+1)%500==0:print('clauses',a,j+1,round(time.monotonic()-tic,2),flush=True)
    q=[normalize(b.q)for b in allb.values()]
    k,h=similarity(q[:len(tr)],q[len(tr):])
    valid=np.concatenate(row)
    arrays=dict(nodes=np.concatenate(node),edges=np.concatenate(arc),role=valid,
        ID=np.concatenate(ids),length=np.asarray(length),mask=np.concatenate(mask),
        gram=np.concatenate((k,h)),lexical=np.concatenate(first))
    assert (valid==1).sum()==len(arrays['nodes'])and(valid==2).sum()==len(arrays['edges'])
    np.savez_compressed(path.with_suffix('.npz'),**arrays)
    y=dict(a=a,train=list(tr),dev=list(dv),roles=channels,names=list(names),job=os.environ['SLURM_JOB_ID'],
         sha=sha(path.with_suffix('.npz')),code={p.name:sha(p)for p in files()+folders},wall=time.monotonic()-tic)
    print('public',a,len(valid),np.bincount(valid),len(arrays['mask']),arrays['mask'].sum(),len(names),round(y['wall'],2),write(path.with_suffix('.json'),y),flush=True)
def load(a):
    path=stem(a);v=read(path.with_suffix('.json'))
    for p in files()+paths(AREACODES[a]):assert v['code'][p.name]==sha(p)
    assert v['sha']==sha(path.with_suffix('.npz'))
    with np.load(path.with_suffix('.npz'),allow_pickle=False)as f:arrays=dict(f.items())
    return v,arrays
def network(m,a,meta,T):
    # Use only positions on which a decision can depend. Check all original shard and observation signatures.
    area=AREACODES[a];h={};inputs={};wt=None;cs={};raw={}
    for j in parts(m,a):
        d,u,x,w=record(m,a,j)
        assert read(d/'review.json')['done']==sha(d/'done.json')
        cs[str(j)]=[d.name,sha(d/'review.json')]
        z=checked('olmo'+m,area,j,len(parts(m,a)))
        if wt is None:wt=w
        assert np.array_equal(w,wt)
        base=0
        for split,k in u['keys']:
            assert k not in inputs
            v=z[split,k].ravel()
            inputs[k]=x[base:base+len(v)];raw[k]=v
            base+=len(v)
        assert base==len(x)
    order=meta['train']+meta['dev']
    assert set(inputs)==set(order) and len(order)==len(inputs)
    t=T['role'];mask=t>0
    r=np.concatenate([raw[k]for k in order])
    assert len(t)==len(r)
    hidden=np.empty((mask.sum(),wt.shape[1]),np.float32)
    s=k0=0
    for k in order:
        size=len(raw[k]);use=mask[s:s+size];n=int(use.sum())
        hidden[k0:k0+n]=inputs[k][use]
        k0+=n;s+=size
    assert k0==len(hidden)
    return hidden,wt,r,cs
if __name__=='__main__':collect(sys.argv[1])


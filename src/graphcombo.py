"""332. Public features, with independently checked alignment between graph prompts and menu slots."""
from graphslate import load,locate,ROOT,OUT,AREACODES,write,sha,read,files,K
from graphbasis import record,parts,code
from graph_engine import boards,checked,planner
from pathlib import Path
import sys,numpy as np,os,time
def dependencies():return files()+code()+[ROOT/'src'/'graphcombo.py']
def origin(m,b):return OUT/('combo332_'+m+'_'+b)
def weights(n):
    a=np.zeros(15)
    a[:n]=1./np.sqrt(n)
    a[n:2*n-1]=.65/np.sqrt(n-1.)
    return a
def collect(m,b):
    tic=time.monotonic()
    z,A=load(m,b)
    area=AREACODES[b];uids=z['train']+z['dev']
    boards0={**boards(area,'stream'),**boards(area,'dev')}
    assert list(boards0)==uids
    d=origin(m,b)
    res={};wt=None;checks={};delta=0.
    for t in parts(m,b):
        f,meta,x,w=record(m,b,t)
        audit=read(f/'review.json');assert audit['done']==sha(f/'done.json')and audit['shard']==t
        checks[str(t)]=[f.name,sha(f/'review.json')]
        raw=checked('olmo'+m,area,t,len(parts(m,b)))
        base=0
        if wt is None:wt=w
        assert np.array_equal(w,wt)
        for split,u in meta['keys']:
            size=len(boards0[u].menu)**2
            assert u not in res
            res[u]=(x[base:base+size],raw[split,u].ravel())
            base+=size
        assert base==len(x)
    assert set(res)==set(uids)
    h=np.empty((len(uids),K,wt.shape[1]),np.float32)
    for i,u in enumerate(uids):
        v=boards0[u]
        assert z['names']==list(v.names)and v.n==A['length'][i]
        terms=A['terms'][i];ident=A['ids'][i]
        coefficient=weights(v.n)
        orig=res[u]
        used=coefficient>0.
        for j,(nodes,links)in enumerate(z['actions'][u]):
            n=tuple(map(tuple,nodes));l=tuple(map(tuple,links))
            assert planner(v,'node').valid(n)and planner(v,'typed_tree',[a for a,c in n]).valid(l)
            assert np.array_equal([a*len(v.menu)+c for a,c in n+l],terms[j,used])
            assert np.array_equal([v.ids[a,c]for a,c in n+l],ident[j,used])
        h[i]=np.einsum('rad,a->rd',orig[0][terms[:,used]],coefficient[used])
        logits=h[i].astype(float)@(wt[1].astype(float)-wt[0].astype(float))
        delta=max(delta,float(abs(logits-orig[1][terms]@coefficient).max()))
        assert delta<.001
        if (i+1)%800==0:print('checked',m,b,i+1,round(time.monotonic()-tic,3),delta,flush=True)
    assert not d.with_suffix('.json').exists()
    np.save(d.with_suffix('.npy'),h)
    np.savez(d.with_suffix('.npz'),wt=wt,weight=np.stack([weights(k)for k in A['length']]))
    report=dict(m=m,b=b,job=os.environ['SLURM_JOB_ID'],delta=delta,code={p.name:sha(p)for p in dependencies()},checks=checks,
        cards=sha(locate(m,b).with_suffix('.json')),H=sha(d.with_suffix('.npy')),W=sha(d.with_suffix('.npz')),wall=time.monotonic()-tic)
    print('verified',m,b,h.shape,delta,round(report['wall'],3),write(d.with_suffix('.json'),report),flush=True)
def public(m,b):
    z,A=load(m,b)
    d=origin(m,b);v=read(d.with_suffix('.json'))
    for p in dependencies():assert sha(p)==v['code'][p.name]
    assert v['cards']==sha(locate(m,b).with_suffix('.json'))
    for name,sig in v['checks'].values():assert sha(ROOT/'runs'/name/'review.json')==sig
    assert v['H']==sha(d.with_suffix('.npy'))and v['W']==sha(d.with_suffix('.npz'))
    A['H']=np.load(d.with_suffix('.npy'),mmap_mode='r')
    with np.load(d.with_suffix('.npz'),allow_pickle=False)as f:A.update(dict(f.items()))
    return z,A
if __name__=='__main__':collect(*sys.argv[1:])


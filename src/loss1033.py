"""Acquire per-response losses before changing any weights, on verified practice only."""
import os,sys,time,sqlite3
from collections import Counter
from pathlib import Path
import numpy as np
import update1011 as sw
from update1011 import u,f,r,p,q,v,c,l,ap,br,ROOT,sha,read,put,hx,CAP,dump,parse
DOC=ROOT/"notes/1033_pre.md"
def context(m,s,a="NLL"):
    assert a=="NLL"
    b,w,book,d,sig=u.context(m,s,"T")
    files=[Path(__file__),DOC,Path(sw.__file__),sw.D2]
    return b,w,book,d,dict(sig,arm=a,files={**sig["files"],**c.pins(files)})
def design(tk,b,book,d,m,s):
    items,stats=u.verified_set(tk,b,book,d,m,s,"Four")
    rows,j=u.trainset(tk,b,book,items,stats,"T")
    data=dict(**j,bill=l.summarize(rows))
    return rows,items,data
def compute(engine,rows):
    import torch
    engine.net.eval();raw=[];pad=0
    with torch.no_grad():
        for step in rows:
            batch=[(i,p0,y) for i,(key,p0,y,w) in enumerate(step)]
            result=[None]*len(step)
            for micro in ap.core.stepsizes(sorted(batch,key=lambda x:len(x[1])+len(x[2])),tokens=engine.budget):
                ids,target,owner,pos=ap.core.pack(engine.tok,micro)
                pad+=int(ids.numel())
                hidden=engine.decoder(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
                logits=l.readout(engine,hidden[owner,pos]).float()
                loss=torch.nn.functional.cross_entropy(logits,target,reduction="none")
                val=logits.gather(1,target[:,None]).squeeze(1)
                norm=torch.logsumexp(logits,1)
                top=logits.argmax(1)
                stats=torch.stack([loss,val,norm,top.float()],1).cpu().tolist()
                off=0
                for j,_,y in micro:
                    assert result[j] is None
                    result[j]=stats[off:off+len(y)];off+=len(y)
                assert off==len(stats)
                del hidden,logits,loss
            raw.append(result)
    return raw,pad
def score(rows,raw):
    out=[];hits=[];length=[]
    for given,batch in zip(rows,raw,strict=True):
        assert len(given)==len(batch) and len(batch)%4==0
        for (k,pi,y,w),pred in zip(given,batch,strict=True):
            assert len(pred)==len(y)
            nll,v0,normal,top=np.array(pred,float).T
            assert np.isfinite(pred).all() and nll.min()>=0
            assert np.allclose(nll,normal-v0,atol=5e-5,rtol=1e-5)
            assert np.all(top>=0) and np.all(top==top.astype(int))
            out.append(float(nll.mean()))
            hits.append(int(np.all(top==y)))
            length.append(len(y))
    reshape=lambda x:np.array(x).reshape(-1,4)
    nll=reshape(out);correct=reshape(hits);tokens=reshape(length)
    y=reshape([w for step in rows for _,_,_,w in step])
    assert np.isin(y,[0.,1.]).all()
    independent=np.array([u.alloc(w,"Four","I") for w in y])
    switch=y.copy();switch[(y==[1,0,0,1]).all(1)]=[0,1,1,0]
    contrast=np.array([1,-1,-1,1])
    a,b,c0,d=y.T;det=(a*d-b*c0)/y.sum(1)
    assert np.allclose(y-independent,det[:,None]*contrast)
    H=nll@contrast
    assert np.allclose((nll*(y-independent)).sum(1),det*H)
    capable=(((a==d)&(b==c0))&(y.sum(1)>0))
    count=[int(capable[i:i+4].sum()) for i in range(0,len(capable),4)]
    analysis=dict(eligible=int(capable.sum()),by_step=dict(Counter(map(str,count))),
             e_mean=float(H[capable].mean()) if capable.any() else None,
             equal_rows=int((correct==y).sum()),n_rows=int(y.size))
    for a0,weights in [("T",y),("I",independent),("Switch",switch)]:
        losses=[(nll[i:i+4]*weights[i:i+4]).sum()/weights[i:i+4].sum() for i in range(0,len(nll),4)]
        analysis[a0]=dict(step_mean=float(np.mean(losses)),global_mean=float((nll*weights).sum()/weights.sum()),
            agreement=float((weights[:,0]+weights[:,3]).sum()/weights.sum()),steps=losses)
    return dict(analysis=analysis,loss=nll.tolist(),token_lengths=tokens.tolist(),teacher_greedy=correct.tolist())
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,book,d,sig=context(m,s,a)
    assert not c.dest(1033,m,s,a).exists()
    folder=c.folder(1033,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    rows,items,details=design(q.r.CachedSize(engine.tok),b,book,d,m,s)
    raw,pad=compute(engine,rows)
    put(folder/"generations.json",raw)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,padded=pad,hashes=f.assets(folder),
            seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    b,w,book,d,sig=context(m,s,a)
    folder=c.folder(1033,m,s,a,job);z=read(folder/"sealed.json")
    assert z["sig"]==sig and z["job"]==job and z["hashes"]==f.assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,items,details=design(tk,b,book,d,m,s)
    assert details==z["details"]
    y=read(folder/"generations.json")
    scores=score(rows,y)
    result=dict(model=m,seed=s,arm=a,details=details,seconds=z["seconds"],padded=z["padded"],peak=z["peak"],**scores)
    summary=scores["analysis"]
    print(m,{k:v0 if k not in ("T","I","Switch") else v0["step_mean"] for k,v0 in summary.items()},flush=True)
    c.certify(folder,c.dest(1033,m,s,a),result,job)
def pre(m,s="94301"):
    b,w,book,d,sig=context(m,s)
    rows,items,z=design(q.r.CachedSize(c.get_tokenizer(m)),b,book,d,m,s)
    t=c.dest(1001,m,s,"T")
    if (t/"checked.json").exists():
        data=read(t/"summary.json")
        assert data["cost"]==z["bill"]
        assert all(z[k]==v0 for k,v0 in data["details"].items() if k in z)
    fake=[[[[1.0,4.,5.,tok] for tok in y] for k,_,y,w0 in step] for step in rows]
    probe=score(rows,fake)
    assert np.isclose(probe["analysis"]["I"]["step_mean"],1.)
    print(m,"passed",probe["analysis"]["eligible"],probe["analysis"]["by_step"],flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

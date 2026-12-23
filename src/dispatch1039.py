"""Workspaces that persist and codes that change. Matched offline updates."""
import os,sys,time,sqlite3,json
from pathlib import Path
import numpy as np
import learn1032 as prior
import scope1038 as agent
from scope1038 import c,ROOT,q,r,l,read,sha,hx,put,ap,br
from learn1032 import ARMS,prep,assets,train
DOC=ROOT/"notes/1039_pre.md"
def context(m,s,a):
    assert a in ARMS
    b,w,sig=agent.context(m,s,"B")
    folder,proof=agent.earlier.w10.previous(1038,m,s,"B",sig,False)
    dep=[Path(__file__),DOC,Path(agent.__file__),agent.DOC,Path(prior.__file__),prior.DOC,
           Path(agent.earlier.u.__file__),Path(agent.earlier.w10.__file__),w,*proof]
    return b,w,folder,dict(model=m,seed=s,arm=a,files={**sig["files"],**c.pins(dep)})
def dataset(tk,b,folder,m,s):
    rows,meta,info=agent.encode(tk,b,True)
    ev,test,evinfo=agent.encode(tk,b,False)
    parent=read(c.dest(1038,m,s,"B")/"summary.json")
    assert parent["details"]==dict(eval=evinfo,practice=info)
    data=agent.summarize(meta,read(folder/"generations.json")["practice"],info["tokens"],True)
    assert json.loads(json.dumps(data))==parent["practice"]
    hit=data["values"]["hit"];choices=data["values"]["choice"]
    ids=sorted([i for i,y in enumerate(hit) if sum(y)],key=lambda i:hx(["944order",int(s),"shared",meta[i]["key"]]))
    assert len(hit)==413 and len(ids)>0 and len(set(ids))==len(ids)
    examples=[]
    for i in ids:
        req=meta[i];cells=agent.task(req,True)
        methods=[req["methods"][c0[1]] for c0 in cells]
        target=[agent.describe(req,c0)[1] for c0 in cells]
        assert all(sorted(t)==list(range(46)) for t in methods)
        seen={v0.index(choice) for v0,choice,correct in zip(methods,choices[i],hit[i]) if correct}
        assert len(seen)==1
        sem=next(iter(seen))
        assert sem==req["op"]*2+req["scope"]
        assert all(v0[sem]==t for v0,t in zip(methods,target)) and target==data["values"]["truth"][i]
        examples.append((i,rows[4*i:4*i+4],methods,target,hit[i]))
    assert info["tokens"]==evinfo["tokens"] and max(map(len,rows))*4<=12288 and len(ev)==7380
    return examples,ev,test,dict(practice=info,eval=evinfo)
def replayloss(scores,example,details,denom):
    _,_,methods,target,_,w=example
    x=np.asarray(scores,dtype=np.float64)
    assert x.shape==(4,46) and np.isfinite(x).all()
    z=x-x.max(1,keepdims=True)
    logp=z-np.log(np.exp(z).sum(1,keepdims=True))
    ce,kl=0.,0.
    for j in range(4):
        alt=j^details["xor"]
        pref=logp[j,methods[j]]
        per=logp[alt,methods[alt]]
        delta=np.exp(per)@(per-pref)
        assert delta>=-1.e-10
        kl+=w[j]*delta
        ce-=w[j]*logp[j,target[j]]
    return (ce+details["coeff"]*kl)/denom,ce/denom,kl/denom

def checkbill(steps,details,bill):
    losses=[]
    for n,(step,block) in enumerate(zip(steps,bill,strict=True)):
        assert block["ids"]==[t[0] for t in step]
        assert np.isfinite(block["grad"]) and block["grad"]>=0
        assert abs(block["lr"]-ap.core.adjust(n,len(steps),l.LR))<1e-10
        denom=sum(sum(y) for _,_,_,_,y,_ in step)
        assert denom>0
        ss=[]
        for scores,ex,stored in zip(block["logits"],step,block["loss"],strict=True):
            rec=replayloss(scores,ex,details,denom)
            assert abs(rec[0]-stored)<3e-5+abs(stored)*1.e-5,(n,rec,stored)
            ss.append(rec)
        losses.append(np.sum(ss,axis=0))
    return np.array(losses).mean(0).tolist()

def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,parent,sig=context(m,s,a)
    assert not c.dest(1039,m,s,a).exists()
    folder=c.folder(1039,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    examples,ev,test,info=dataset(q.r.CachedSize(engine.tok),b,parent,m,s)
    steps,details=prep(examples,a,info)
    print(m,a,details["mass"],details["changed"],details["matched"],flush=True)
    bill=train(engine,steps,details)
    ap.core.save(engine,folder/"adapter.safetensors")
    put(folder/"training.json",bill)
    t1=time.monotonic();print("trained",a,round(t1-t0,2),flush=True)
    out=agent.compute(engine,ev,info["eval"]["tokens"])
    put(folder/"generations.json",dict(eval=out))
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,hashes=assets(folder),
        seconds=time.monotonic()-t0,prep_train_s=t1-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    b,w,parent,sig=context(m,s,a)
    folder=c.folder(1039,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(folder)
    examples,ev,test,info=dataset(q.r.CachedSize(c.get_tokenizer(m)),b,parent,m,s)
    steps,details=prep(examples,a,info)
    assert details==z["details"]
    loss=checkbill(steps,details,read(folder/"training.json"))
    out=read(folder/"generations.json")
    assert set(out)=={"eval"}
    data=agent.summarize(test,out["eval"],info["eval"]["tokens"],False)
    print(m,a,np.mean(data["values"]["hit"],axis=0),loss,flush=True)
    c.certify(folder,c.dest(1039,m,s,a),dict(model=m,seed=s,arm=a,details=details,eval=data,
        seconds=z["seconds"],peak=z["peak"],prep_train_s=z["prep_train_s"],loss=loss),job)

def pre(m,s="94301"):
    b,w,parent,sig=context(m,s,"T")
    examples,ev,test,info=dataset(q.r.CachedSize(c.get_tokenizer(m)),b,parent,m,s)
    assert len(ev)==7380 and set(info)=={"eval","practice"}
    rng=np.random.default_rng(1039)
    for a in ARMS:
        steps,details=prep(examples,a,info)
        if a=="T":base=details
        assert all(details[k]==base[k] for k in ("common","ids","n","mass","steps","inp","pad"))
        assert details["steps"]>1
        # A distribution expressed in semantic coordinates yields zero KL for any pair.
        sample=steps[0][0]
        _,_,methods,target,y,w=sample
        z=rng.normal(size=46)
        scores=[z[np.argsort(row)] for row in methods]
        comb,ce,kl=replayloss(scores,sample,details,sum(y))
        assert abs(kl)<1e-8 and ce>0 and abs(ce-comb)<1.e-9
        comb,ce,kl=replayloss(rng.normal(size=(4,46)),sample,details,sum(y))
        assert (kl>0)==a.startswith("KL")
        assert len(ap.core.__file__)>0 and np.isfinite(ap.core.adjust(1,len(steps),l.LR))
        print(m,a,details["n"],details["mass"],details["changed"],details["matched"],details["on_missed"],flush=True)
    print(m,"passed",flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])



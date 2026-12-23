"""Constrained supervised replays and semantic consistency with a common valid action set."""
import os,sys,time,sqlite3,json,itertools
from pathlib import Path
import numpy as np
import handle1031 as agent
from handle1031 import f,r,p,q,v,c,l,ap,br,ROOT,sha,read,put,hx,earlier
DOC=ROOT/"notes/1032_pre.md"
ARMS=("T","I","Switch","U","Cross","Match","KLJoint","KLExample","KLMenu","KLJoint10","KLMenu10","KLExample10")

def context(m,s,a):
    assert a in ARMS
    b,w,sig=agent.context(m,s,"B")
    folder,proof=earlier.w10.previous(1031,m,s,"B",sig,False)
    dep=[Path(__file__),DOC,Path(agent.__file__),agent.DOC,Path(earlier.u.__file__),
           Path(earlier.w10.__file__),w,*proof]
    return b,w,folder,dict(model=m,seed=s,arm=a,files={**sig["files"],**c.pins(dep)})

def intervention(a):
    if a.startswith("KL"):
        b=a.removesuffix("10")
        return {"KLJoint":3,"KLMenu":2,"KLExample":1}[b],.1 if b!=a else 1.
    return 0,0.

def allocate(y,a):
    y=np.asarray(y,float)
    assert y.shape==(4,) and np.isin(y,[0,1]).all() and y.sum()>0
    if a=="Switch":
        w=np.array([0.,1.,1.,0.]) if (y==[1,0,0,1]).all() else y
        assert sorted(y)==sorted(w)
    else:
        policy="T" if a.startswith("KL") else ("Aligned" if a=="Match" else a)
        w=earlier.u.alloc(y,"Four",policy)
    assert w.min()>=0 and abs(w.sum()-y.sum())<1e-10
    if a not in ("U","Match","Cross"):
        for k in (0,1):
            assert np.allclose(y.reshape(2,2).sum(k),w.reshape(2,2).sum(k))
    if a=="T" or a.startswith("KL"):assert np.array_equal(w,y)
    return w.tolist()

def dataset(tk,b,folder,m,s):
    rows,meta,info=agent.encode(tk,b,True)
    ev,test,evinfo=agent.encode(tk,b,False)
    parent=read(c.dest(1031,m,s,"B")/"summary.json")
    assert parent["details"]==dict(eval=evinfo,practice=info)
    raw=read(folder/"generations.json")["practice"]
    data=agent.summarize(meta,raw,info["tokens"],True)
    assert json.loads(json.dumps(data))==parent["practice"]
    hit=data["values"]["hit"]
    choices=data["values"]["choice"]
    def sort(i):return hx(["944order",int(s),"shared",meta[i]["key"]])
    ids=sorted([i for i,y in enumerate(hit) if sum(y)],key=sort)
    assert ids and len(set(ids))==len(ids)
    examples=[]
    for i in ids:
        i0=meta[i]
        methods=[i0["methods"][k//2] for k in range(4)]
        assert all(sorted(t)==list(range(23)) for t in methods)
        target=[i0["target"][k//2] for k in range(4)]
        seen={v0.index(choice) for v0,choice,correct in zip(methods,choices[i],hit[i]) if correct}
        assert len(seen)==1 and all(v0[next(iter(seen))]==t for v0,t in zip(methods,target))
        examples.append((i,rows[4*i:4*i+4],methods,target,hit[i]))
    assert info["tokens"]==evinfo["tokens"]
    assert max(max(map(len,ids0)) for _,ids0,_,_,_ in examples)*4<=12288
    return examples,ev,test,dict(practice=info,eval=evinfo)

def prep(examples,a,details):
    steps=[];mass=matched=nonzero=altered=outside=0;ids=[];weights=[];inp=pad=0
    for k,(i,ps,methods,target,y) in enumerate(examples):
        if k%4==0:steps.append([])
        w=allocate(y,a)
        for j in range(4):
            if w[j]>0 and a not in ("U","Cross","Match"):
                assert sum(y[2*(j//2):2*(j//2)+2])>0
        steps[-1].append((i,ps,methods,target,y,w))
        ids.append(i);weights.append(w);mass+=sum(y)
        matched+=w[0]+w[3];nonzero+=sum(v0>0 for v0 in w)
        altered+=int(not np.allclose(w,y));outside+=sum(t for t,b0 in zip(w,y) if not b0)
        inp+=sum(map(len,ps));pad+=max(map(len,ps))*4
    return steps,dict(**details,common=hx(examples),ids=hx(ids),weights=hx(weights),steps=len(steps),
          n=len(ids),mass=mass,matched=round(matched,7),nonzero=nonzero,changed=altered,inp=inp,pad=pad,
          on_missed=round(outside,7),xor=intervention(a)[0],coeff=intervention(a)[1],lr=l.LR)

def train(engine,steps,details):
    import torch
    engine.opt=None
    opt=torch.optim.AdamW(engine.params,lr=l.LR,weight_decay=.01,fused=True)
    engine.net.train()
    device="cuda"
    vocab=torch.as_tensor(details["practice"]["tokens"],device=device)
    idx=torch.arange(4,device=device)
    alt=idx^details["xor"]
    bill=[];padded=0
    for k,step in enumerate(steps):
        denom=sum(sum(y) for _,_,_,_,y,_ in step)
        for g in opt.param_groups:g["lr"]=ap.core.adjust(k,len(steps),l.LR)
        opt.zero_grad(set_to_none=True)
        hist=[];losses=[]
        for i,ps,methods,target,y,w in step:
            arr=np.full((4,max(map(len,ps))),engine.tok.pad_token_id,dtype=np.int64)
            for j,row in enumerate(ps):arr[j,:len(row)]=row
            padded+=arr.size
            last=torch.as_tensor([len(row)-1 for row in ps],device=device)
            h=engine.decoder(input_ids=torch.as_tensor(arr,device=device),use_cache=False,return_dict=True).last_hidden_state
            logits=l.readout(engine,h[idx,last]).float()[:,vocab]
            logp=torch.nn.functional.log_softmax(logits,dim=1)
            ce=-logp[idx,torch.as_tensor(target,device=device)]
            semantic=torch.gather(logp,1,torch.as_tensor(methods,device=device))
            pert=semantic[alt]
            kl=(pert.exp()*(pert-semantic.detach())).sum(1)
            weights=torch.as_tensor(w,device=device,dtype=torch.float32)
            loss=(weights*(ce+details["coeff"]*kl)).sum()/denom
            loss.backward()
            hist.append(logits.detach())
            losses.append(loss.detach())
            del h,logits,logp,ce,semantic,pert,kl,loss
        norm=torch.nn.utils.clip_grad_norm_(engine.params,1.,error_if_nonfinite=True)
        opt.step()
        bill.append(dict(logits=torch.stack(hist).tolist(),ids=[t[0] for t in step],
                   loss=torch.stack(losses).tolist(),grad=float(norm),lr=opt.param_groups[0]["lr"]))
    opt.zero_grad(set_to_none=True)
    engine.net.eval()
    assert padded==details["pad"]
    return bill

def replayloss(scores,example,details,denom):
    _,_,methods,target,_,w=example
    x=np.asarray(scores,dtype=np.float64)
    assert x.shape==(4,23) and np.isfinite(x).all()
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

def assets(folder):
    return {**r.assets(folder,True),**c.pins([folder/"training.json"])}
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,parent,sig=context(m,s,a)
    assert not c.dest(1032,m,s,a).exists()
    folder=c.folder(1032,m,s,a,job);folder.mkdir(exist_ok=False)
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
    folder=c.folder(1032,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(folder)
    examples,ev,test,info=dataset(q.r.CachedSize(c.get_tokenizer(m)),b,parent,m,s)
    steps,details=prep(examples,a,info)
    assert details==z["details"]
    loss=checkbill(steps,details,read(folder/"training.json"))
    out=read(folder/"generations.json")
    assert set(out)=={"eval"}
    data=agent.summarize(test,out["eval"],info["eval"]["tokens"],False)
    print(m,a,np.mean(data["values"]["hit"],axis=0),loss,flush=True)
    c.certify(folder,c.dest(1032,m,s,a),dict(model=m,seed=s,arm=a,details=details,eval=data,
        seconds=z["seconds"],peak=z["peak"],prep_train_s=z["prep_train_s"],loss=loss),job)

def pre(m,s="94301"):
    b,w,parent,sig=context(m,s,"T")
    examples,ev,test,info=dataset(q.r.CachedSize(c.get_tokenizer(m)),b,parent,m,s)
    assert len(ev)==4380 and set(info)=={"eval","practice"}
    rng=np.random.default_rng(1032)
    for a in ARMS:
        steps,details=prep(examples,a,info)
        if a=="T":base=details
        assert all(details[k]==base[k] for k in ("common","ids","n","mass","steps","inp","pad"))
        assert details["steps"]>1
        # A distribution expressed in semantic coordinates yields zero KL for any pair.
        sample=steps[0][0]
        _,_,methods,target,y,w=sample
        z=rng.normal(size=23)
        scores=[z[np.argsort(row)] for row in methods]
        comb,ce,kl=replayloss(scores,sample,details,sum(y))
        assert abs(kl)<1e-8 and ce>0 and abs(ce-comb)<1.e-9
        comb,ce,kl=replayloss(rng.normal(size=(4,23)),sample,details,sum(y))
        assert (kl>0)==a.startswith("KL")
        assert len(ap.core.__file__)>0 and np.isfinite(ap.core.adjust(1,len(steps),l.LR))
        print(m,a,details["n"],details["mass"],details["changed"],details["matched"],details["on_missed"],flush=True)
    print(m,"passed",flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])


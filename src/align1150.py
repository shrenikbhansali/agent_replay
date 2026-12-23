"""Rank competing demonstrations by exact LoRA gradient inner products before practice."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
import sys,time,sqlite3
from pathlib import Path
import numpy as np
import score1110 as base
from score1110 import c,l,br,q,ap,sha,read,put,hx,ROOT,st,rule,color
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1150_pre.md"
TASK=c.P/"1132/locked.json"
PRIOR=c.P/"1110/all.json"
LOCK=c.P/"1150/locked.json"
MODELS=("gr8","phi14","olmo13")
SEED="115001"
ARM="Gram"
NAMES=("Dot","Cosine","Norm","Self","Shared")
def context(m,s,a):
    assert s==SEED and a==ARM and m in MODELS
    by,sig=base.context(m,base.TAG,"Pair")
    sig.update(study=1150,arm=a,seed=s)
    sig["files"].update(c.pins([HERE,DOC,TASK,PRIOR,base.HERE,base.DOC,Path(ap.core.__file__),Path(st.__file__)]))
    prev=read(PRIOR)
    for p,v in prev["pins"].items():assert sig["files"].setdefault(p,v)==v and sha(ROOT/p)==v
    return by,sig,prev["values"]
def prepare(tk,m,by,prev):
    items,info=base.pack(tk,by)
    assert info==prev[m]["info"]
    for k in "GD":
        seed,z,data,w,texts=by[k]
        keys=info[k]["ids"]
        assert all(t["info"][k]["ids"]==keys for t in prev.values())
        assert len(keys)==len(set(keys))==(229 if k=="G" else 114)
        order=rule.selected(z,seed)
        steps=[order.index(i)//4+1 for i in keys]
        if k=="D":
            lock=read(TASK)["plan"]
            assert len(lock)==14
            for v in lock.values():
                for h in ("Large","Small"):
                    assert steps[keys.index(v[h])]==v["step"] and v["step"]!=4
            names=[data[0]["wave1"][i]["service"] for i in keys]
        else:
            assert steps[keys.index(107)]==18
            names=[data[0]["practice"][i]["edit"] for i in keys]
        info[k].update(steps=steps,groups=names)
    return items,info

def gram(r,rows):
    import torch
    n=len(rows)//4
    assert n in (114,229) and n*4==len(rows)
    r.net.eval()
    width=sum(x.numel() for x in r.params)
    assert width<=32000000
    g=torch.empty((n,width),dtype=torch.float32,device="cuda")
    losses=[];norm=[];t0=time.monotonic()
    for j in range(n):
        r.net.zero_grad(set_to_none=True)
        total=torch.zeros((),device="cuda",dtype=torch.float32)
        batch=[(k,p,a) for k,(_,p,a) in enumerate(rows[j*4:j*4+4])]
        for micro in ap.core.stepsizes(batch,tokens=min(4096,r.budget)):
            ids,target,owner,pos=ap.core.pack(r.tok,micro)
            hidden=r.decoder(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
            logits=l.readout(r,hidden[owner,pos])
            ce=torch.nn.functional.cross_entropy(logits.float(),target,reduction="none")
            signs=torch.tensor([(-.5 if k in (0,3) else .5)/len(a) for k,p,a in micro],device="cuda",dtype=torch.float32)
            value=(ce*signs[owner]).sum()
            value.backward()
            total+=value.detach()
            del logits,hidden,ce,value,ids,target,owner,pos
        losses.append(float(total))
        with torch.no_grad():
            assert all(p.grad is not None and p.grad.dtype==torch.float32 for p in r.params)
            torch.cat([p.grad.reshape(-1) for p in r.params],out=g[j])
            norm.append(float(torch.linalg.vector_norm(g[j],dtype=torch.float64)))
        if not j%30:print(j,width,round(time.monotonic()-t0,2),flush=True)
    r.net.zero_grad(set_to_none=True)
    # Form all inner products directly, accumulating the feature chunks in float64.
    acc=torch.zeros((n,n),device="cuda",dtype=torch.float64)
    for part in g.split(32768,dim=1):
        block=part.contiguous().double()
        acc+=block@block.T
        del block
    result=dict(matrix=acc.cpu().tolist(),norm=norm,margin=losses,cols=width,rows=n,
                seconds=time.monotonic()-t0)
    del acc,g
    return result

def forecast(domain,k,info,prev,m):
    n=len(info["ids"])
    assert domain["rows"]==n and 0<domain["cols"]<=32000000
    g=np.asarray(domain["matrix"],float)
    norm=np.asarray(domain["norm"],float)
    assert g.shape==(n,n) and (norm>0).all() and np.isfinite(g).all()
    assert np.allclose(g,g.T,atol=1e-9,rtol=1e-9)
    assert np.allclose(np.diag(g),norm**2,atol=1e-8,rtol=1e-7)
    cosine=g/norm[:,None]/norm[None,:]
    smallest=float(np.linalg.eigvalsh(cosine).min())
    assert smallest>=-1e-6 and np.abs(cosine).max()<=1+1e-6
    ids=np.asarray(info["ids"]);step=np.asarray(info["steps"]);group=np.asarray(info["groups"])
    ref=step!=4 if k=="D" else ids!=107
    keep=(step[:,None]!=step[None,:])&ref[None,:]
    assert (keep.sum(1)>=100).all()
    w=keep/keep.sum(1)[:,None]
    dot=(g*w).sum(1)
    reference=np.asarray([np.sqrt(g[np.ix_(q,q)].mean()) for q in keep])
    assert (reference>0).all()
    aligned=dot/(reference*norm)
    assert np.abs(aligned).max()<=1+1e-6
    margin=np.array([u["decisions"][k]["margin"] for u in prev.values()])
    old=np.array(prev[m]["decisions"][k]["margin"])
    now=np.array(domain["margin"])
    assert old.shape==now.shape==(n,) and np.isfinite(now).all()
    err=np.abs(old-now)
    scores=dict(Dot=dot,Cosine=aligned,Norm=norm,Self=old,Shared=margin.mean(0))
    all0={str(i):{name:float(x[j]) for name,x in scores.items()} for j,i in enumerate(ids)}
    same=group[:,None]==group[None,:]
    outside=keep&ref[:,None]&np.tri(n,k=-1,dtype=bool)
    return dict(scores=all0,min_eigen=smallest,error=float(err.max()),average_error=float(err.mean()),
        predictions_agree=int((np.sign(old)==np.sign(now)).sum()),
        reference=hx(reference.tolist()),matrix=hx(domain["matrix"]),
        groups={name:dict(n=int(ok.sum()),mean=float(cosine[ok].mean())) for name,ok in
                (("same",outside&same),("different",outside&~same))})
def pre(m):
    by,sig,prev=context(m,SEED,ARM)
    items,info=prepare(q.r.CachedSize(c.get_tokenizer(m)),m,by,prev)
    for k in "GD":
        n=len(info[k]["ids"])
        x=forecast(dict(rows=n,cols=n,matrix=np.eye(n).tolist(),norm=np.ones(n),margin=prev[m]["decisions"][k]["margin"]),k,info[k],prev,m)
        assert all(v["Dot"]==v["Cosine"]==0 for v in x["scores"].values())
        print("passed",m,k,len(items[k]),n,flush=True)

def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];tic=time.monotonic()
    by,sig,prev=context(m,s,a)
    assert not c.dest(1150,m,s,a).exists()
    f=c.folder(1150,m,s,a,job);f.mkdir(exist_ok=False)
    r=br.init(m,by["G"][0],f,by["G"][3])
    items,info=prepare(q.r.CachedSize(r.tok),m,by,prev)
    torch.use_deterministic_algorithms(True)
    initial={};matrices={}
    for k in "DG":
        ap.core.loadweights(r,by[k][3]);initial[k]=color.initial(r)
        assert initial[k]==prev[m]["initial"][k]
        matrices[k]=gram(r,items[k])
        assert initial[k]==color.initial(r)
        print(k,len(items[k]),round(time.monotonic()-tic,2),flush=True)
    put(f/"scores.json",matrices)
    assert sig==context(m,s,a)[1]
    put(f/"sealed.json",dict(sig=sig,job=job,hashes=base.assets(f),initial=initial,info=info,
        seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated()),True)
def inspect(m,s,a,job,pins):
    by,sig,prev=context(m,s,a)
    f=c.folder(1150,m,s,a,job);seal=read(f/"sealed.json")
    assert seal["sig"]==sig and seal["job"]==job and seal["hashes"]==base.assets(f)
    assert seal["initial"]==prev[m]["initial"]
    pins.update(sig["files"]);pins.update(seal["hashes"]);pins.update(c.pins([f/"sealed.json"]))
    matrices=read(f/"scores.json")
    info=seal["info"]
    assert all(matrices[k]["cols"]==read(f/"environment.json")["trainable"] for k in "DG")
    scores={k:forecast(matrices[k],k,info[k],prev,m) for k in "DG"}
    print(m,[(k,scores[k]["error"],scores[k]["predictions_agree"]) for k in "DG"],flush=True)
    return f,dict(scores=scores,initial=seal["initial"],domain=info,seconds=seal["seconds"],peak=seal["peak"])
def verify(job,m,s,a):
    by,_,prev=context(m,s,a)
    f,v=inspect(m,s,a,job,{})
    _,info=prepare(q.r.CachedSize(c.get_tokenizer(m)),m,by,prev)
    assert info==v["domain"]
    c.certify(f,c.dest(1150,m,s,a),v,job)
def lock():
    assert not (c.P/"1132/panel.json").exists()
    pins=c.pins([HERE,DOC,TASK,PRIOR])
    scores={};jobs={}
    for m in MODELS:
        proof=read(c.dest(1150,m,SEED,ARM)/"checked.json")
        x=st.check(1150,m,SEED,ARM,pins)
        f,v=inspect(m,SEED,ARM,proof["gpu"],pins)
        assert sha(f/"sealed.json")==proof["sealed"]
        for k in "DG":
            assert np.isclose(x["scores"][k]["min_eigen"],v["scores"][k]["min_eigen"],atol=1e-9)
            v["scores"][k]["min_eigen"]=x["scores"][k]["min_eigen"]
        assert v==x
        scores[m]=x;jobs[m]=[proof["gpu"],proof["cpu"]]
    st.export(LOCK,dict(job=os.environ["SLURM_JOB_ID"],jobs=jobs,pins=pins,values=scores,plan=read(TASK)["plan"]))
if __name__=="__main__":
    {"pre":pre,"lock":lock,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

"""Precommit to a step on a single fresh replay using only old approved A/B actions."""
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import os,sys,time,sqlite3,hashlib,math
import numpy as np
import sense1087 as sense
import bare1089 as bare
from sense1087 import c,ROOT,br,l,q,ap,read,put,hx,sha,maps,receipt,CAP,d,old,order
DOC=ROOT/"notes/1091_pre.md"
HERE=Path(__file__).resolve()
POINTS=(8,16,32,48,64)
SALTS=("Cedar","Elm","Original","Reverse","Oak","Ash")
def split(a):
    method,salt=a.split("_")
    assert method in ("I","T") and salt in SALTS
    return method,salt
def context(m,s,a):
    method,salt=split(a)
    task,ref,src,path,sig=order.context(m,s,method+"_Identity")
    return task,ref,src,path,dict(arm=a,model=m,seed=s,initial=sig["initial"],
          files={**sig["files"],**c.pins([HERE,DOC,order.HERE,order.DOC,Path(l.__file__),Path(ap.core.__file__),
            bare.HERE,bare.DOC,sense.HERE,sense.DOC])})
def select_probes(tk,m,s,group):
    (items,anchors),info=sense.build(tk,m,s,group)
    subset=set()
    for edit in d.EDITS:
        first=next(row[0] for row in info["records"] if row[1]==edit)
        subset.add(first)
    assert len(subset)==4
    ob=[];notes=[];heads=[];out=[];counts=Counter()
    for j,r in enumerate(info["records"]):
        if r[0] not in subset or r[2] not in ("Primary","Full"):continue
        notes.append(r);heads.append(anchors[j])
        k=r[2];out.append(len(items[2*j][2]))
        for u,x,y in items[2*j:2*j+2]:
            assert u//2==j
            ob.append((len(ob),x,y))
            counts[k]+=len(x)+len(y)
            counts[k+"_output"]+=len(y)
            if u%2==0:counts[k+"_one"]+=len(x)+len(y)
    assert len(ob)==96 and len(heads)==len(notes)==48
    assert Counter(r[2] for r in notes)=={"Primary":32,"Full":16}
    return (ob,heads),dict(questions=notes,positive_lengths=out,positives=hx(ob),first=hx(heads),
        tokens=dict(counts),available=info["eligible"],subset=sorted(subset))
def move(rows,salt):
    n=len(rows);assert n==64
    idx=list(range(n))
    if salt=="Reverse":idx.reverse()
    elif salt!="Original":idx.sort(key=lambda i:hx(["1091",salt,i]))
    moved=[rows[j] for j in idx]
    stamps=list(map(hx,rows))
    assert len(set(stamps))==64 and Counter(stamps)==Counter(map(hx,moved))
    assert l.summarize(moved)==l.summarize(rows)
    return moved,dict(order=hx(moved),positions=idx,reference=hx(rows),batches=hx(sorted(stamps)))
def prep(tk,m,s,a,task,ref,src,path):
    method,salt=split(a)
    rows,ids,stamp=order.prep(tk,m,s,method+"_Identity",task,ref,src,path)
    seq,meta=move(rows,salt)
    assert meta["batches"]==stamp["batches"] and meta["reference"]==stamp["reference"]
    probes,info=select_probes(tk,m,s,(task,ref,src,path))
    return seq,ids,probes,dict(**meta,base=stamp["base"],probes=info)
def logsigmoid(v):
    return min(v,0.)-math.log1p(math.exp(-abs(v)))
def choose(trace,info):
    assert set(trace)==set(map(str,POINTS))
    results={k:[] for k in ("Mask","Full","Likelihood","First")}
    full=[j for j,row in enumerate(info["questions"]) if row[2]=="Full"]
    masked=[j for j,row in enumerate(info["questions"]) if row[2]=="Primary"]
    assert len(full)==16 and len(masked)==32
    for i in POINTS:
        x=trace[str(i)]
        v=np.array(x,dtype=float)
        assert v.shape==(48,4) and np.isfinite(v).all() and (v[:,:2]<=1e-4).all()
        assert np.allclose(v[:,0]-v[:,1],v[:,2],atol=1e-4)
        for tag,idx,col in (("Mask",masked,2),("Full",full,2),("First",masked,3)):
            results[tag].append(math.fsum(logsigmoid(x[j][col]) for j in idx)/len(idx))
        results["Likelihood"].append(math.fsum(x[j][0] for j in full)/sum(info["positive_lengths"][j] for j in full))
    decision={key:POINTS[max(range(len(arr)),key=lambda j:arr[j])] for key,arr in results.items()}
    decision.update(Half=32,End=64)
    return dict(metrics=results,choices=decision)
def capture(r):
    from safetensors.torch import save
    import torch
    x={k:v.detach().cpu().contiguous() for k,v in r.net.named_parameters() if v.requires_grad}
    assert x and len(x)==len(r.params) and all(torch.isfinite(v).all() for v in x.values())
    return save(x)
def reload(r,blob):
    from safetensors.torch import load
    import torch
    x=load(blob)
    with torch.no_grad():
        for k,v in r.net.named_parameters():
            if not v.requires_grad:continue
            value=x.pop(k)
            assert value.dtype==v.dtype and value.shape==v.shape
            v.copy_(value)
    assert not x
def digest(blob):return hashlib.sha256(blob).hexdigest()
def check_loaded(r,blob):
    from safetensors.torch import load
    import torch
    x=load(blob)
    for k,v in r.net.named_parameters():
        if v.requires_grad:assert torch.equal(v.detach().cpu(),x.pop(k))
    assert not x
def train(r,rows,probes,lr=l.LR,token_weight=None):
    """Normalize response loss per example, then weight inside the optimizer step.

    Row indices, not dataset IDs, address weights so repeated presentations can
    receive independent masses, including explicit zero-credit control forwards.
    """
    import torch
    core=ap.core
    r.opt=None
    opt=torch.optim.AdamW(r.params,lr=lr,weight_decay=.01,fused=True)
    r.net.train()
    bill=l.summarize(rows);trace={};saved={};cost={}
    bill.update(padded=0,loss=[],grad=[],lr=lr)
    for j,step in enumerate(rows):
        batch=[(i,p,a) for i,(k,p,a,w) in enumerate(step)]
        mass=sum(w for _,_,_,w in step)
        assert mass>0
        for g in opt.param_groups:g["lr"]=core.adjust(j,len(rows),lr)
        opt.zero_grad(set_to_none=True)
        loss_total=torch.zeros((),device="cuda")
        for micro in core.stepsizes(sorted(batch,key=lambda x:len(x[1])+len(x[2])),tokens=r.budget):
            ids,target,owner,pos=core.pack(r.tok,micro)
            bill["padded"]+=int(ids.numel())
            hidden=r.decoder(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
            logits=l.readout(r,hidden[owner,pos])
            losses=torch.nn.functional.cross_entropy(logits.float(),target,reduction="none")
            if token_weight is None:
                weights=torch.tensor([step[i][3]/len(a) for i,p,a in micro],device="cuda",dtype=torch.float32)[owner]
            else:
                weights=torch.tensor([w for i,p,a in micro for w in token_weight(step[i])],device="cuda",dtype=torch.float32)
            loss=(losses*weights).sum()/mass
            loss.backward();loss_total+=loss.detach()
            del ids,hidden,logits,losses,loss,weights
        norm=torch.nn.utils.clip_grad_norm_(r.params,1.,error_if_nonfinite=True)
        opt.step()
        bill["loss"].append(round(float(loss_total),8))
        bill["grad"].append(round(float(norm),7))
        if j+1 in POINTS:
            t0=time.monotonic()
            key=str(j+1);saved[key]=capture(r)
            trace[key]=sense.measure(r,probes)
            cost[key]=time.monotonic()-t0
            print("assess",key,round(cost[key],2),flush=True)
    opt.zero_grad(set_to_none=True)
    r.net.eval()
    return bill,trace,saved,cost

def trial(tk,m,s,a,group):
    rows,ids,probes,info=prep(tk,m,s,a,*group)
    return rows,ids,probes,info
def assets(folder):
    return c.pins([folder/k for k in ("environment.json","decision.json","generations.json",
        "adapter.safetensors","end.safetensors")])
def validate(dec,info):
    assert dec["design"]==info and set(dec["weights"])==set(map(str,POINTS))
    measured=choose(dec["trace"],info["probes"])
    assert dec["forecast"]["choices"]==measured["choices"]
    for k,v in measured["metrics"].items():
        assert np.allclose(dec["forecast"]["metrics"][k],v,rtol=1e-12,atol=1e-30)
    assert len(set(dec["weights"].values()))==len(POINTS)
def run(m,s,a):
    import torch
    start=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    *group,sig=context(m,s,a)
    folder=c.folder(1091,m,s,a,job);folder.mkdir(exist_ok=False)
    assert not c.dest(1091,m,s,a).exists()
    r=br.init(m,s,folder,group[2]/"adapter.safetensors")
    tk=q.r.CachedSize(r.tok)
    rows,ids,probes,info=trial(tk,m,s,a,group)
    bill,trace,states,cost=train(r,rows,probes)
    check_loaded(r,states["64"])
    forecast=choose(trace,info["probes"])
    dec=dict(job=job,sig=sig,design=info,trace=trace,forecast=forecast,
          weights={i:digest(blob) for i,blob in states.items()},cost=cost)
    validate(dec,info)
    for file,step in (("adapter.safetensors",forecast["choices"]["Mask"]),("end.safetensors",64)):
        with (folder/file).open("xb") as handle:handle.write(states[str(step)])
        assert sha(folder/file)==dec["weights"][str(step)]
    put(folder/"decision.json",dec)
    lock=sha(folder/"decision.json")
    train_time=time.monotonic()-start
    print("chosen",m,s,a,forecast["choices"],lock,flush=True)
    raw={}
    for step in POINTS:
        blob=states[str(step)]
        reload(r,blob);check_loaded(r,blob)
        for name,seq in ids.items():raw[str(step)+"_"+name]=l.generate(r,seq,cap=CAP)
        print("done",step,round(time.monotonic()-start,1),flush=True)
    put(folder/"generations.json",raw)
    assert sha(folder/"decision.json")==lock and sig==context(m,s,a)[-1]
    put(folder/"sealed.json",dict(job=job,sig=sig,steps=hx(rows),bill=bill,lock=lock,hashes=assets(folder),
           seconds=time.monotonic()-start,train=train_time,peak=torch.cuda.max_memory_allocated()),True)
def index(raw,ids):
    pred=[];ptr={}
    for k,seq in raw.items():
        step,name=k.split("_")
        assert int(step) in POINTS and name in ids and len(seq)==len(ids[name])
        ptr[k]=list(range(len(pred),len(pred)+len(seq)));pred.extend(seq)
    assert len(ptr)==len(POINTS)*len(ids)
    return pred,ptr
def verify(job,m,s,a):
    *group,sig=context(m,s,a)
    folder=c.folder(1091,m,s,a,job);z=read(folder/"sealed.json")
    assert z["sig"]==sig and z["job"]==job and z["hashes"]==assets(folder)
    assert z["lock"]==sha(folder/"decision.json")
    dec=read(folder/"decision.json");assert dec["sig"]==sig and dec["job"]==job
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,probes,info=trial(tk,m,s,a,group)
    assert z["steps"]==hx(rows)==info["order"]
    l.checkbill(z["bill"],rows)
    validate(dec,info)
    for file,key in (("adapter.safetensors","Mask"),("end.safetensors","End")):
        assert sha(folder/file)==dec["weights"][str(dec["forecast"]["choices"][key])]
    raw=read(folder/"generations.json")
    out,rendered=bare.expand(tk,group[0],group[1],*index(raw,ids))
    receipt.register(folder,1091,job,m,s,a,dict(panels=out,details=info,prediction=dec["forecast"],
          times=dec["cost"],sizes=dec["weights"],seconds=z["seconds"],train=z["train"],peak=z["peak"],
          cost=l.summarize(rows),padded=z["bill"]["padded"]),rendered)
def pre(m,s,method="I"):
    import torch
    *group,sig=context(m,s,method+"_Original")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,probes,info=trial(tk,m,s,method+"_Original",group)
    assert len({move(rows,salt)[1]["order"] for salt in SALTS})==len(SALTS)
    test=torch.nn.Linear(6,4)
    r=SimpleNamespace(net=test,params=list(test.parameters()))
    blobs={}
    for n in POINTS:
        with torch.no_grad():test.bias.add_(.1)
        blobs[str(n)]=capture(r)
    synthetic={}
    for n in POINTS:
        buf=blobs[str(n)];reload(r,buf);check_loaded(r,buf)
        synthetic[str(n)]=[[-1.,-1.-float(n),float(n),-float(n)]]*48
    dec=dict(trace=synthetic,design=info,forecast=choose(synthetic,info["probes"]),
                   weights={k:digest(v) for k,v in blobs.items()})
    validate(dec,info)
    assert dec["forecast"]["choices"]==dict(Mask=64,Full=64,Likelihood=8,First=8,Half=32,End=64)
    print("passed",m,s,method,info["probes"]["tokens"],l.summarize(rows),flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

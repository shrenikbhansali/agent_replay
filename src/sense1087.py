"""An audit using only matched practice completions and redactions of their own client headings."""
from pathlib import Path
import os,time,sys,sqlite3,math,itertools
import numpy as np
import ordering1079b as order
from ordering1079b import c,ROOT,br,l,q,ap,read,put,hx,sha,maps,receipt,CAP,old
from maps1066 import d
DOC=ROOT/"notes/1087_pre.md"
HERE=Path(__file__).resolve()
METHODS=("Primary","Full","NoOrder","BothBare","Conflict")
ROLES=("Earlier","Current")
SAMPLES=["Mix"+str(i) for i in range(1,7)]
def split(a):
    method,grp=a.split("_")
    assert method in ("I","T") and grp in ("Mix","Prior","First","Second")
    labels={"Mix":SAMPLES,"Prior":["Identity","Reverse","Rotate"],"First":SAMPLES[:3],"Second":SAMPLES[3:]}[grp]
    return method,labels
def weights(m,s,method,arm):
    # Never read an outcome or generations file for the newly scored adapter.
    a=method+"_"+arm
    path=c.dest(1079,m,s,a)/"checked.json"
    proof=read(path)
    f=c.folder(1079,m,s,a,proof["gpu"])
    seal=read(f/"sealed.json")
    assert proof["sealed"]==sha(f/"sealed.json") and seal["job"]==proof["gpu"]
    sig=seal["sig"]
    assert sig["model"]==m and sig["seed"]==s and sig["arm"]==a
    assert all(sig["files"][k]==h for k,h in c.pins([order.HERE,order.DOC]).items())
    src=f/"adapter.safetensors"
    assert sha(src)==seal["hashes"][str(src.relative_to(ROOT))]
    return src,sig["initial"],seal["design"]["batches"],c.pins([path,f/"sealed.json",src])
def history(m,s):
    groups,ref,src,path,pins=old.history(m,s)
    return (groups,ref,src,path),{**pins,**c.pins([HERE,DOC,order.HERE,order.DOC,old.HERE,old.DOC,Path(ap.core.__file__),Path(l.__file__)])}
def context(m,s,a):
    method,arms=split(a)
    original,pins=history(m,s)
    start=sha(original[2]/"adapter.safetensors")
    files={};common=set()
    for arm in arms:
        w,initial,batches,more=weights(m,s,method,arm)
        assert initial==start
        common.add(batches)
        pins.update(more);files[arm]=w
    assert len(common)==1
    return original,files,dict(model=m,seed=s,arm=a,files=pins,batches=next(iter(common)),initial=start)
def wording(x,cur,prev,name,role):
    def head(j,where):
        raw=d.heading(j)
        label,axis=raw.split(". ",1)
        assert label.startswith("WMS ") and axis.startswith("Each corner is ordered")
        if name=="BothBare":return axis
        if name=="Full" or role!=where:return raw
        if name=="Primary":return axis
        if name=="NoOrder":return label+"."
        assert name=="Conflict"
        return d.heading(1-j).split(". ",1)[0]+". "+axis
    oldtext=d.prompt(x,0,cur,prev)
    intro,tail=oldtext.split("\n\nPrevious client: ")
    prior,tail=tail.split("\nPrevious export: ")
    middle,current=tail.split("\n\nCurrent client: ")
    assert prior==d.heading(prev) and current==d.heading(cur)
    txt=intro+"\n\nPrevious client: "+head(prev,"Earlier")+"\nPrevious export: "+middle+"\n\nCurrent client: "+head(cur,"Current")
    assert (txt==oldtext)==(name=="Full")
    return txt
def choose(xs,bits):
    ok=[j for j,y in enumerate(bits["exact"]) if y[0] and y[3]]
    ok.sort(key=lambda j:hx(["1087",xs[j]["key"]]))
    ids=[]
    for t in d.EDITS:
        ids.extend([j for j in ok if xs[j]["edit"]==t][:4])
    ids+=[j for j in ok if j not in ids][:16-len(ids)]
    assert len(set(ids))==len(ids)==min(16,len(ok)) and ids
    return ids,len(ok)
def build(tk,m,s,group):
    gs,ref,src,path=group
    raw,bits=old.practice(tk,m,s,gs,ref,src,path)
    xs=gs["practice"];ids,n=choose(xs,bits)
    text=[];targets=[];notes=[]
    for j in ids:
        x=xs[j]
        pair=[raw[4*j+i] for i in (0,3)]
        assert all(0<len(y)<=CAP and y[-1]==tk.eos_token_id for y in pair)
        u,v=(maps.valid(tk,y) for y in pair)
        assert u!=v and dict(u,BBOX=list(d.swap(u["BBOX"])))==v
        for name in METHODS:
            roles=ROLES if name in ("Primary","NoOrder","Conflict") else ("Both",)
            for role in roles:
                for cur,prev in d.MAIN:
                    text.append(wording(x,cur,prev,name,role))
                    targets.append((pair[cur],pair[1-cur]))
                    notes.append([x["key"],x["edit"],name,role,cur,prev])
    xx=l.inputs(tk,text);items=[];anchors=[]
    assert len(xx)==len(text)==32*len(ids) and len(set(text))==len(text)
    assert len(set(map(tuple,xx)))==len(xx)
    for j,(x,(good,bad)) in enumerate(zip(xx,targets,strict=True)):
        assert len(x)+max(len(good),len(bad))<=4096 and good!=bad
        i=next(k for k,(u,v) in enumerate(zip(good,bad)) if u!=v)
        assert tk.eos_token_id not in (good[i],bad[i])
        anchors.append((i,bad[i]))
        items.extend([(j*2,x,good),(j*2+1,x,bad)])
    info=dict(eligible=n,cases=len(ids),records=notes,samples=ids,prompts=hx(text),inputs=hx(items),first=hx(anchors),
         paired=len(xx),tokens=sum(len(x)+len(y) for _,x,y in items),
         out=sum(len(y) for _,x,y in items),longest=max(len(x)+len(y) for _,x,y in items))
    return (items,anchors),info
def measure(r,bundles):
    import torch
    items,anchors=bundles
    was=r.net.training
    total=[];first=[]
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]),torch.no_grad():
        r.net.eval()
        for batch in ap.core.stepsizes(items,tokens=min(4096,r.budget)):
            ids,target,owner,pos=ap.core.pack(r.tok,batch)
            hidden=r.decoder(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
            logits=l.readout(r,hidden[owner,pos]).float()
            scores=-torch.nn.functional.cross_entropy(logits,target,reduction="none")
            begin=0
            for idx,x,y in batch:
                end=begin+len(y)
                total.append(scores[begin:end].sum())
                if idx%2==0:
                    t,alternative=anchors[idx//2]
                    first.append(logits[begin+t,y[t]]-logits[begin+t,alternative])
                begin=end
            assert begin==len(scores)
            del hidden,logits,ids,scores,target,owner,pos
        assert len(first)==len(anchors) and len(total)==2*len(anchors)
        z=torch.stack(total).reshape(-1,2)
        values=torch.stack([z[:,0],z[:,1],z[:,0]-z[:,1],torch.stack(first)],dim=1)
        out=values.cpu().tolist()
        r.net.train(was)
    assert np.isfinite(out).all()
    return out
def metrics(scores):
    x=np.asarray(scores,dtype=np.float64)
    return dict(logscore=float(-np.logaddexp(0.,-x).mean()),margin=float(x.mean()),positive=float((x>0).mean()))
def audit(x,info):
    t=np.asarray(x,dtype=float)
    assert t.shape==(info["paired"],4) and np.isfinite(t).all()
    assert np.max(t[:,:2])<=1e-4 and np.allclose(t[:,2],t[:,0]-t[:,1],atol=.0001)
    out={}
    for name in METHODS:
        ids=[j for j,r in enumerate(info["records"]) if r[2]==name]
        assert len(ids)==info["cases"]*(4 if name in ("Full","BothBare") else 8)
        out[name]=dict(**metrics(t[ids,2]),first=metrics(t[ids,3]),n=len(ids))
    return out
def score(arms,raw,info):
    assert set(arms)==set(raw)
    results={k:audit(raw[k],info) for k in arms}
    orderings={n:sorted(arms,key=lambda a:(-results[a][n]["logscore"],arms.index(a))) for n in METHODS}
    return dict(scores=results,ranks=orderings)
def assets(f):return c.pins([f/t for t in ("environment.json","scores.json")])
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];start=time.monotonic()
    hist,paths,sig=context(m,s,a)
    assert not c.dest(1087,m,s,a).exists()
    f=c.folder(1087,m,s,a,job);f.mkdir(exist_ok=False)
    engine=br.init(m,s,f,None)
    bundle,info=build(q.r.CachedSize(engine.tok),m,s,hist)
    raw={};cost={}
    for name,path in paths.items():
        t=time.monotonic()
        ap.core.loadweights(engine,path)
        raw[name]=measure(engine,bundle)
        cost[name]=time.monotonic()-t
        print("scored",m,s,name,info["paired"],round(cost[name],2),flush=True)
    score(list(paths),raw,info)
    put(f/"scores.json",raw)
    assert sig==context(m,s,a)[-1]
    put(f/"sealed.json",dict(job=job,sig=sig,design=info,hashes=assets(f),
        cost=cost,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    hist,paths,sig=context(m,s,a)
    f=c.folder(1087,m,s,a,job);z=read(f/"sealed.json")
    assert z["job"]==job and sig==z["sig"] and z["hashes"]==assets(f)
    bundle,info=build(q.r.CachedSize(c.get_tokenizer(m)),m,s,hist)
    assert z["design"]==info
    forecast=score(list(paths),read(f/"scores.json"),info)
    body=dict(model=m,seed=s,arm=a,forecast=forecast,design=info,cost=z["cost"],seconds=z["seconds"],peak=z["peak"])
    c.certify(f,c.dest(1087,m,s,a),body,job)
def pre(m,s,method):
    hist,pins=history(m,s)
    tmp,paths,sig=context(m,s,method+"_Prior")
    bundle,info=build(q.r.CachedSize(c.get_tokenizer(m)),m,s,hist)
    pseudo=np.zeros((info["paired"],4))
    fake={a:pseudo.copy() for a in SAMPLES}
    fake["Mix3"][:,[1]]=-1
    fake["Mix3"][:,[2]]=1
    z=score(SAMPLES,fake,info)
    assert all(u[0]=="Mix3" and u[1]=="Mix1" for u in z["ranks"].values())
    print("passed",m,s,method,info["cases"],info["eligible"],info["paired"],info["tokens"],flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])

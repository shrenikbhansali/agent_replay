"""Introduce WMS C using fixed verified AA targets. Preserve client marginals, vary coupling."""
from pathlib import Path
import os,sys,sqlite3,time
from fractions import Fraction as F
from collections import Counter
import ordering1079b as order
from ordering1079b import c,ROOT,br,l,q,ap,read,put,hx,sha,maps,receipt,CAP,old
from maps1066 import d,server
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1086_pre.md"
ARMS=("Local","Mix","Cross","Full","Original","One","Four","Sixteen","SixtyFour")
VARIANTS=((0,0),(0,2),(2,0),(2,2))
def split(a):
    vals=a.split("_")
    method,k=vals[:2];perm=vals[2] if len(vals)>2 else "Identity"
    assert len(vals) in (2,3) and method in ("I","T") and k in ARMS and perm in order.ARMS
    assert (len(vals)==2)==(perm=="Identity")
    return method,k,perm
def context(m,s,a):
    method,k,perm=split(a)
    task,ref,src,path,sig=order.context(m,s,method+"_Identity")
    return task,ref,src,path,dict(model=m,arm=a,seed=s,initial=sig["initial"],files={
        **sig["files"],**c.pins([HERE,DOC,order.HERE,Path(l.__file__)])})
def certify(selected,group,ref):
    asks=[];labels=[]
    for key in selected:
        x=group[key]
        for turn,display in (("0old","old"),("0new","new")):
            v=d.obj(d.area(x,0),0,x[display])
            assert v==d.obj(d.area(x,0),2,x[display])
            for j in (0,2):
                asks.append((j,v));labels.append((key,turn,j))
    results=server.dispatch(asks)
    for (key,t,j),r in zip(labels,results):
        y=ref[key][t]
        assert server.equal(y[0],y[2]) and server.equal(r,y[j]) and r["foreground"]>0
    return dict(rendered=len(results),evidence=hx([[lab,r["pixels"],r["dimensions"]] for lab,r in zip(labels,results)]))
def data(tk,m,s,method,task,ref,src,path):
    mats,ids,info=old.bank(tk,m,s,task,ref,src,path)
    lines,details=old.allocate(mats["exact"],s,method)
    base=dict(**info,**details)
    f,z,pins=order.baseline(m,s,method)
    assert z["steps"]==hx(lines) and z["design"]==base
    l.checkbill(z["bill"],lines)
    group={x["key"]:x for x in task["practice"]}
    aa={k:offers[0] for k,offers,y,yes in mats["exact"]}
    selected=sorted({key for step in lines for key,x,y,w in step if x==aa[key] and w>0},
                    key=lambda key:hx(["1086ranking",s,key]))
    assert len(selected)>=2
    evidence=certify(selected,group,ref)
    prompts=[d.prompt(group[key],0,cur,prev) for key in aa for cur,prev in VARIANTS]
    text=l.inputs(tk,prompts)
    alts={key:text[4*i:4*i+4] for i,key in enumerate(aa)}
    assert len({tuple(x) for x in text})==len(text)
    for key,(a,b,u,v) in alts.items():
        assert a==aa[key] and Counter(a+v)==Counter(b+u)
        assert max(map(len,[a,b,u,v]))+CAP<=4096
    # Every candidate answer whose AA credit can be moved really is the canonical export under both profiles.
    for step in lines:
        for key,x,y,w in step:
            if x==aa[key] and w:
                assert maps.valid(tk,y)==d.intended(group[key],0,0)==d.intended(group[key],0,2)
    receipt0=dict(base=base,eligible=len(selected),ranking=hx(selected),variants=hx(text),
                  reference=hx(lines),**evidence)
    return lines,aa,alts,selected,ids,receipt0
def plan(k,n):
    if k=="Mix":return n//2
    if k=="Cross":return n
    return min(n,{"One":1,"Four":4,"Sixteen":16,"SixtyFour":64}.get(k,0))
def ration(x):
    f=F(x).limit_denominator(12)
    assert float(f)==x and 48%f.denominator==0
    return f
def expand(data,k,perm):
    original,aa,alts,selected,ids,receipt0=data
    crossed=set(selected[:plan(k,len(selected))])
    count=0;mass=F(0);active=0;distinct=set();ordered=[];unweighted=[];weighted=[]
    cells=[F(0)]*4
    for step in original:
        rows=[];raw=[];hist=Counter();outs=Counter()
        for key,x,y,w0 in step:
            w=ration(w0)
            if x!=aa[key]:
                prompts=[x];weights=[w]
            else:
                prompts=alts[key]
                if k=="Original":weights=[w,0,0,0]
                elif k=="Full":weights=[w/4]*4
                elif key in crossed:weights=[0,w/2,w/2,0]
                else:weights=[w/2,0,0,w/2]
                if w:
                    count+=1;mass+=w
                    assert key in selected
                for j,v in enumerate(weights):cells[j]+=v
                if k!="Original":
                    assert weights[0]+weights[1]==weights[0]+weights[2]==w/2
            assert sum(weights)==w
            for prompt,t in zip(prompts,weights):
                assert t>=0 and (48*t)%1==0
                rows.append((key,prompt,y,float(t)))
                raw.append((key,prompt,y))
                if t:
                    active+=1;distinct.add((key,tuple(prompt),tuple(y)))
                    units=int(48*t)
                    hist.update({j:n*units for j,n in Counter(prompt).items()})
                    outs.update({j:n*units for j,n in Counter(y).items()})
        ordered.append(rows);unweighted.append(hx(raw))
        weighted.append(hx([sorted(hist.items()),sorted(outs.items())]))
    assert sum(cells)==mass and count>=len(selected)
    if k!="Original":
        assert cells[0]+cells[1]==cells[0]+cells[2]==cells[1]+cells[3]==mass/2
    bill=l.summarize(ordered);prior=l.summarize(original)
    assert bill["nonzero"]==active==prior["nonzero"]+count*(3 if k=="Full" else 0 if k=="Original" else 1)
    assert bill["steps"]==prior["steps"] and abs(bill["mass"]-prior["mass"])<1e-8
    if perm!="Identity":
        idx=list(range(len(ordered)))
        if perm=="Reverse":idx.reverse()
        elif perm=="Rotate":idx=idx[len(idx)//2:]+idx[:len(idx)//2]
        else:idx.sort(key=lambda i:hx(["1079",perm,i]))
        ordered=[ordered[i] for i in idx]
        assert sorted(idx)==list(range(len(idx)))
    else:idx=list(range(len(ordered)))
    return ordered,ids,dict(**receipt0,permutation=idx,crossed=len(crossed),moved=count,units=str(mass),
                         client=list(map(str,cells)),active=active,distinct=len(distinct),physical=hx(unweighted),
                         tokens=hx(weighted),order=hx(ordered),method=k)
def prep(tk,m,s,a,task,ref,src,path):
    method,k,perm=split(a)
    return expand(data(tk,m,s,method,task,ref,src,path),k,perm)
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    task,ref,src,path,sig=context(m,s,a)
    assert not c.dest(1086,m,s,a).exists()
    folder=c.folder(1086,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,src/"adapter.safetensors")
    tk=q.r.CachedSize(engine.tok)
    rows,ids,meta=prep(tk,m,s,a,task,ref,src,path)
    print(m,s,a,l.summarize(rows),meta["eligible"],meta["crossed"],flush=True)
    bill=l.train(engine,rows)
    ap.core.save(engine,folder/"adapter.safetensors")
    t1=time.monotonic();print("fit",round(t1-t0,2),flush=True)
    raw={}
    for k,t in ids.items():
        raw[k]=l.generate(engine,t,cap=CAP)
        print("completed",k,len(t),round(time.monotonic()-t0,1),flush=True)
    put(folder/"generations.json",raw)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,steps=hx(rows),design=meta,bill=bill,hashes=maps.assets(folder),
            seconds=time.monotonic()-t0,train=t1-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    task,ref,src,path,sig=context(m,s,a)
    folder=c.folder(1086,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==maps.assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,meta=prep(tk,m,s,a,task,ref,src,path)
    assert z["steps"]==hx(rows) and z["design"]==meta
    l.checkbill(z["bill"],rows)
    table,rendered=maps.collect(tk,task,ref,ids,read(folder/"generations.json"))
    receipt.register(folder,1086,job,m,s,a,dict(details=meta,panels=table,train=z["train"],seconds=z["seconds"],
        peak=z["peak"],cost=l.summarize(rows),padded=z["bill"]["padded"]),rendered)
def pre(m,s,method="I"):
    task,ref,src,path,sig=context(m,s,method+"_Local")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    block=data(tk,m,s,method,task,ref,src,path)
    invariants={};main={}
    for k in ARMS:
        rows,ids,meta=expand(block,k,"Identity")
        bill=l.summarize(rows)
        for f in ("base","eligible","ranking","variants","evidence","physical","moved","units","permutation","reference"):
            assert invariants.setdefault(f,meta[f])==meta[f]
        if k!="Original":assert invariants.setdefault("tokens",meta["tokens"])==meta["tokens"]
        if k not in ("Original","Full"):
            for f in ("distinct","active"):assert main.setdefault(f,meta[f])==meta[f]
            assert main.setdefault("bill",bill)==bill
        print(m,s,method,k,meta["eligible"],meta["crossed"],meta["client"],meta["distinct"],meta["rendered"],flush=True)
    old.tempverify(tk,task,ref)
    print("passed",m,s,method,len(invariants),main["bill"],flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

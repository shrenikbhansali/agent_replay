"""One-step replacement with three steps of optimizer momentum, scored on previously approved texts."""
import os,time,sqlite3,sys
from pathlib import Path
import numpy as np
import branch1103 as b
import census1107 as g
import cxstats as st
from census1107 import t,c,br,hx,read,put,sha,q,l,ap,color,ROOT,rule
from branch1103 import sense,snapshot,restore
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1108_pre.md"
def context(m,s,a):
    assert a=="Local"
    z,data,w,sig,texts,units=g.context(m,s,"P00")
    ck=c.dest(1095,m,s,"G_olmo7")/"checked.json"
    cert=read(ck)
    path=c.folder(1095,m,s,"G_olmo7",cert["gpu"])/"sealed.json"
    assert sha(path)==cert["sealed"]
    prev=read(path)
    assert prev["job"]==cert["gpu"] and prev["sig"]==g.f.context(m,s,"G_olmo7")[3]
    sig.update(study=1108,arm=a)
    del sig["block"]
    sig["files"].update(c.pins([HERE,DOC,b.HERE,b.DOC,sense.HERE,sense.DOC,path,ck]))
    return z,data,w,sig,texts,units,prev
def probes(z,data,lookup):
    practice=data[0]["practice"]
    eligible=[i for i in lookup if not all(z["masks"][t.SOURCE][i])]
    assert len(eligible)==20
    eligible.sort(key=lambda i:hx([1108,practice[i]["key"]]))
    chosen=[i for e in g.geo.d.EDITS for i in [k for k in eligible if practice[k]["edit"]==e][:2]]
    assert len(set(chosen))==8
    items=[];anchors=[];records=[]
    for i in chosen:
        obs=lookup[i];pair=[obs[0][2],obs[3][2]]
        for (k,x,y),(cur,prev) in zip(obs,g.geo.d.MAIN,strict=True):
            assert k==practice[i]["key"]+"_"+str(cur)+str(prev) and y==pair[cur]
            other=pair[1-cur]
            j=next(j for j,(a,d) in enumerate(zip(y,other)) if a!=d)
            anchors.append((j,other[j]))
            records.append([i,cur,prev,len(y)])
            for label in (y,other):
                assert len(x+label)<=4096
                items.append((len(items),x,label))
    assert len(records)==32 and len(anchors)==32 and len(items)==64
    return (items,anchors),dict(choices=chosen,records=records,inputs=hx(items),first=hx(anchors),
          tokens=sum(len(x)+len(y) for _,x,y in items))
def prep(m,s,tk,z,data,texts,units,prev):
    u,ref,tests,checks=g.prepare(tk,z,texts,data,s)
    assert checks["base"]==prev["steps"]
    ids=rule.selected(z,s);lookup=dict(zip(ids,u,strict=True))
    items,info=probes(z,data,lookup)
    blocks,_=g.frame(z,data,s)
    targets=[i for a,v in blocks.items() if 0<int(a[1:])<=(38 if m in ("gr8","olmo13") else 4) for i in v]
    assert 107 not in targets and len(targets)==len(set(targets)) and not set(targets).intersection(info["choices"])
    assert len(targets) in (24,228)
    changes={};pairs=[]
    for j,row in enumerate(ref):
        for slot,i in enumerate(ids[j*4:j*4+4]):
            if i not in targets:continue
            assert units[i]["step"]==j+1 and units[i]["slot"]==slot
            zz,cert=g.select(z,texts,i)
            assert cert["literal"]==checks["literal"]
            vals,audit=rule.distribute(zz,s,t.SOURCE)
            assert vals[j*4+slot]==1 and sum(vals)==audit["conversion"]==1
            alt=[(k,x,y,1-w if a//4==slot else w) for a,(k,x,y,w) in enumerate(row)]
            assert l.summarize([alt])==l.summarize([row])
            assert [v[3] for v in alt[slot*4:slot*4+4]]==[0.,1.,1.,0.]
            if len(pairs)%19==0:
                a1,_=g.steps(z,texts,u,s,ref,checks,units[i])
                assert a1[j]==alt
            changes[i]=alt
            pairs.append([i,j])
    assert set(targets)==set(changes)
    return ref,changes,items,dict(probes=info,checks=checks,pairs=pairs,hash=hx(changes))
def step(r,opt,batch,j):
    import torch
    n=sum(w for _,_,_,w in batch);assert n>0
    for g in opt.param_groups:g["lr"]=ap.core.adjust(j,63,l.LR)
    opt.zero_grad(set_to_none=True)
    total=torch.zeros((),device="cuda");padded=0
    data=[(i,p,a) for i,(k,p,a,w) in enumerate(batch)]
    for micro in ap.core.stepsizes(sorted(data,key=lambda x:len(x[1])+len(x[2])),tokens=r.budget):
        ids,target,owner,pos=ap.core.pack(r.tok,micro)
        padded+=int(ids.numel())
        hidden=r.decoder(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
        logits=l.readout(r,hidden[owner,pos])
        losses=torch.nn.functional.cross_entropy(logits.float(),target,reduction="none")
        weights=torch.tensor([batch[i][3]/len(a) for i,p,a in micro],device="cuda",dtype=torch.float32)[owner]
        loss=(losses*weights).sum()/n
        loss.backward();total+=loss.detach()
        del ids,hidden,logits,losses,loss,weights
    norm=torch.nn.utils.clip_grad_norm_(r.params,1.,error_if_nonfinite=True)
    opt.step()
    return [round(float(total),8),round(float(norm),7),padded]
def train(r,ref,changes,items,info):
    import torch
    assert len(ref)==63
    opt=torch.optim.AdamW(r.params,lr=l.LR,weight_decay=.01,fused=True)
    r.net.train();bill=l.summarize(ref);hist={};trace={};cost={}
    needed={min(j+d,62) for i,j in info["pairs"] for d in (0,3)}
    bill.update(padded=0,loss=[],grad=[],lr=l.LR)
    for j,row in enumerate(ref):
        for i,jj in info["pairs"]:
            if jj!=j:continue
            start=time.monotonic();buf=snapshot(r,opt);v={}
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                last=min(62-j,3)
                for d in range(last+1):
                    record=step(r,opt,changes[i] if d==0 else ref[j+d],j+d)
                    if d in (0,last):
                        v[str(d)]=dict(step=record,probes=sense.measure(r,items))
            restore(r,opt,buf)
            del buf
            trace[str(i)]=v;cost[str(i)]=time.monotonic()-start
        loss,grad,padded=step(r,opt,row,j)
        if j in needed:hist[str(j)]=sense.measure(r,items)
        bill["loss"].append(loss);bill["grad"].append(grad);bill["padded"]+=padded
        if j%5==0:print(j,len(trace),round(sum(cost.values()),1),flush=True)
    opt.zero_grad(set_to_none=True);r.net.eval()
    return dict(bill=bill,reference=hist,trace=trace,cost=cost)
def measures(x,info):
    m=b.measures(x,info)
    z=np.asarray(x,float)[np.isin(np.arange(32)%4,[1,2])]
    m.update(first=float(z[:,3].mean()),margin=float(z[:,2].mean()))
    return m
def effects(obj,info):
    out={};trace=obj["trace"];hist=obj["reference"];bill=obj["bill"]
    assert set(trace)=={str(i) for i,j in info["pairs"]}
    rates=[ap.core.adjust(j,63,l.LR) for j in range(63)]
    for i,j in info["pairs"]:
        delta={}
        for d in (0,3):
            h=min(62-j,d)
            alt=trace[str(i)][str(h)]
            x=measures(alt["probes"],info)
            y=measures(hist[str(j+h)],info)
            for k in x:delta[k+("3" if d else "")]=x[k]-y[k]
        extra=trace[str(i)]["0"]["step"][0]-bill["loss"][j]
        delta.update(Rate=rates[j],Early=-j,Loss=extra,Scaled=extra*rates[j],
                     Momentum=sum(r*.9**k for k,r in enumerate(rates[j:])))
        assert np.isfinite(list(delta.values())).all()
        out[str(i)]=delta
    return out
def assets(f):return c.pins([f/"environment.json",f/"scores.json"])
def run(m,s,a):
    import torch
    tic=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    z,data,w,sig,texts,units,prev=context(m,s,a)
    assert not c.dest(1108,m,s,a).exists()
    f=c.folder(1108,m,s,a,job);f.mkdir(exist_ok=False)
    r=br.init(m,s,f,w)
    assert color.initial(r)==prev["initial"]
    ref,alt,items,info=prep(m,s,q.r.CachedSize(r.tok),z,data,texts,units,prev)
    out=train(r,ref,alt,items,info)
    coef=effects(out,info)
    put(f/"scores.json",out)
    assert sig==context(m,s,a)[3]
    put(f/"sealed.json",dict(job=job,sig=sig,hashes=assets(f),info=info,coef=coef,trained=color.initial(r),
        cost=out["cost"],seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    z,data,w,sig,texts,units,prev=context(m,s,a)
    f=c.folder(1108,m,s,a,job);seal=read(f/"sealed.json")
    assert seal["sig"]==sig and seal["job"]==job and seal["hashes"]==assets(f)
    ref,alt,items,info=prep(m,s,q.r.CachedSize(c.get_tokenizer(m)),z,data,texts,units,prev)
    assert info==seal["info"]
    scores=read(f/"scores.json")
    coef=effects(scores,info)
    for k,v in coef.items():
        for h,x in v.items():assert np.isclose(x,seal["coef"][k][h],atol=1e-12,rtol=1e-12)
    l.checkbill(scores["bill"],ref)
    assert scores["bill"]["padded"]==prev["bill"]["padded"]
    offsets={k:float(np.max(np.abs(np.asarray(scores["bill"][k])-prev["bill"][k]))) for k in ("loss","grad")}
    c.certify(f,c.dest(1108,m,s,a),dict(model=m,seed=s,arm=a,coef=coef,
          design=info,max_abs=offsets,initial=prev["initial"],trained=seal["trained"],times=scores["cost"],
          seconds=seal["seconds"],peak=seal["peak"]),job)
def pre(m):
    s=g.SEED
    z,data,w,sig,texts,units,prev=context(m,s,"Local")
    ref,alt,items,info=prep(m,s,q.r.CachedSize(c.get_tokenizer(m)),z,data,texts,units,prev)
    fake=dict(bill=prev["bill"],reference={},trace={})
    for i,j in info["pairs"]:
        unit={}
        for d in (0,min(3,62-j)):
            fake["reference"][str(j+d)]=[[-1.,-1.,0.,0.]]*32
            unit[str(d)]=dict(probes=[[-1.,-2.,1.,0.]]*32,step=[prev["bill"]["loss"][j]+1,1.,100])
        fake["trace"][str(i)]=unit
    coef=effects(fake,info)
    assert all(np.isclose(v["X3"],np.log(2)-np.logaddexp(0.,-1.)) and np.isclose(v["Loss"],1.) for v in coef.values())
    print("passed",m,len(alt),info["probes"]["choices"],info["probes"]["tokens"],flush=True)
def lock(tag,ms):
    pins=c.pins([HERE,DOC,Path(st.__file__)])
    values={};s=g.SEED;a="Local"
    for m in ms.split(","):
        z=st.check(1108,m,s,a,pins)
        proof=read(c.dest(1108,m,s,a)/"checked.json")
        f=c.folder(1108,m,s,a,proof["gpu"]);seal=read(f/"sealed.json")
        assert sha(f/"sealed.json")==proof["sealed"] and seal["hashes"]==assets(f)
        assert z["design"]==seal["info"] and seal["sig"]==context(m,s,a)[3]
        assert z["coef"]==effects(read(f/"scores.json"),seal["info"])
        pins.update(seal["hashes"]);pins.update(c.pins([f/"sealed.json"]));pins.update(seal["sig"]["files"])
        values[m]=z
        print(m,len(z["coef"]),z["max_abs"],flush=True)
    st.export(st.RESULTS/"1108"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=pins,values=values))
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify,"lock":lock}[sys.argv[1]](*sys.argv[2:])

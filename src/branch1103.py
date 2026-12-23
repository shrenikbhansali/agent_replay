"""Local replacement at five tied steps, measured without outcome access on just eight archived input pairs."""
import os,sys,sqlite3,time,copy,itertools
from pathlib import Path
import numpy as np
import dedup1101 as t
import sense1087 as sense
import cxstats as st
from dedup1101 import c,br,sha,l,q,ap,hx,read,put,ROOT
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1103_pre.md"
def reference(m,s,order):
    last="Last"+("" if order=="Original" else "_"+order)
    z,data,wt,sig=t.context(m,s,last)
    proof=c.dest(1101,m,s,last)/"checked.json"
    cert=read(proof)
    prior=c.folder(1101,m,s,last,cert["gpu"])/"sealed.json"
    assert cert["sealed"]==sha(prior)
    prev=read(prior)
    assert prev["sig"]==sig and prev["job"]==cert["gpu"]
    sig={**sig,"arm":order,"files":{**sig["files"],**c.pins([HERE,DOC,sense.HERE,sense.DOC,proof,prior])}}
    return z,data,wt,sig,prev
def probes(z,data,packed):
    xs=data[0]["practice"];ids,units=packed[:2]
    assert len(xs)==len(ids)==len(units)==256
    eligible=[i for i,flags in enumerate(z["masks"][t.TEACHER]) if flags==[1,0,0,1]]
    eligible.sort(key=lambda i:hx([1103,xs[i]["key"]]))
    chosen=[i for edit in sense.d.EDITS for i in [j for j in eligible if xs[j]["edit"]==edit][:2]]
    assert len(eligible)==250 and len(set(chosen))==8 and not set(chosen).intersection(t.TIES)
    lookup=dict(zip(ids,units,strict=True))
    items=[];anchors=[];records=[]
    for i in chosen:
        obs=lookup[i]
        pair=[obs[p][2] for p in (0,3)]
        assert pair[0]!=pair[1]
        for (key,x,y),(cur,prev) in zip(obs,sense.d.MAIN,strict=True):
            assert key==xs[i]["key"]+"_"+str(cur)+str(prev) and y==pair[cur]
            other=pair[1-cur]
            split=next(j for j,(a,b) in enumerate(zip(y,other)) if a!=b)
            anchors.append((split,other[split]))
            records.append([i,cur,prev,len(y)])
            for label in (y,other):
                assert len(label)+len(x)<=4096
                items.append((len(items),x,label))
    assert len(records)==32 and len(anchors)==32 and len(items)==64
    return (items,anchors),dict(choices=chosen,records=records,inputs=hx(items),first=hx(anchors),
          tokens=sum(len(x)+len(y) for _,x,y in items))
def prep(tk,z,data,s,order,prev):
    packed=t.full.units(tk,z,s,data)
    ref,_,meta=t.assign(z,packed,"Last",order)
    alt,_,a=t.assign(z,packed,"First",order)
    assert prev["steps"]==hx(ref) and meta==prev["details"]
    assert all(meta[k]==a[k] for k in ("physical","retained","cost","answers","schedule","step_mass","steps_of_ties"))
    pairs=meta["steps_of_ties"]
    assert [i for i,j in pairs]==list(t.TIES) and len(set(j for i,j in pairs))==5
    assert [j for j in range(64) if ref[j]!=alt[j]]==sorted(j for i,j in pairs)
    assert max(j for i,j in pairs)<=60
    samples,info=probes(z,data,packed)
    return ref,alt,samples,dict(probes=info,base=hx(ref),changes=hx(alt),pairs=pairs)
def step(r,opt,batch,j):
    import torch
    n=sum(w for _,_,_,w in batch);assert n>0
    for g in opt.param_groups:g["lr"]=ap.core.adjust(j,64,l.LR)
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
def snapshot(r,opt):
    return ([p.detach().clone() for p in r.params],copy.deepcopy(opt.state_dict()))
def restore(r,opt,buf):
    import torch
    w,state=buf
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        for p,a in zip(r.params,w,strict=True):p.copy_(a)
    opt.load_state_dict(state)
    assert all(torch.equal(p,a) for p,a in zip(r.params,w,strict=True))
    check=opt.state_dict()
    assert check["param_groups"]==state["param_groups"] and check["state"].keys()==state["state"].keys()
    for i,v in state["state"].items():
        assert v.keys()==check["state"][i].keys()
        assert all(torch.equal(check["state"][i][key],u) for key,u in v.items())
def train(r,ref,alt,items,info):
    import torch
    opt=torch.optim.AdamW(r.params,lr=l.LR,weight_decay=.01,fused=True)
    r.net.train();bill=l.summarize(ref);hist={};trace={};cost={}
    times={j:i for i,j in info["pairs"]}
    needed=set(times)|{j+3 for j in times}
    bill.update(padded=0,loss=[],grad=[],lr=l.LR)
    for j,row in enumerate(ref):
        if j in times:
            tic=time.monotonic()
            buf=snapshot(r,opt)
            v={}
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                for k in range(4):
                    b=alt[j] if k==0 else ref[j+k]
                    stepstats=step(r,opt,b,j+k)
                    if k in (0,3):v[str(k)]=dict(step=stepstats,probes=sense.measure(r,items))
            restore(r,opt,buf)
            del buf
            trace[str(times[j])]=v
            cost[str(times[j])]=time.monotonic()-tic
            print("restored",times[j],j,flush=True)
        loss,grad,padded=step(r,opt,row,j)
        if j in needed:hist[str(j)]=sense.measure(r,items)
        bill["loss"].append(loss);bill["grad"].append(grad);bill["padded"]+=padded
    opt.zero_grad(set_to_none=True)
    r.net.eval()
    return dict(bill=bill,reference=hist,trace=trace,cost=cost)
def measures(x,info):
    a=np.asarray(x,dtype=float)
    assert a.shape==(32,4) and np.all(np.isfinite(a)) and a[:,:2].max()<=.0001
    assert np.allclose(a[:,0]-a[:,1],a[:,2],atol=.0001)
    z=-np.logaddexp(0.,-a[:,2])
    assert [(u[1],u[2]) for u in info["probes"]["records"]]==list(sense.d.MAIN)*8
    idx=np.arange(32)%4
    conflict=(idx==1)|(idx==2)
    n=np.asarray(info["probes"]["records"])[:,3]
    return dict(X=float(z[conflict].mean()),AB=float(z[idx==1].mean()),BA=float(z[idx==2].mean()),
                All=float(z.mean()),LL=float(a[conflict,0].sum()/n[conflict].sum()))
def effects(obj,info):
    out={};trace=obj["trace"];hist=obj["reference"];bill=obj["bill"]
    assert set(trace)==set(map(str,t.TIES)) and len(info["pairs"])==5
    for i,j in info["pairs"]:
        assert i==t.TIES[len(out)]
        delta={}
        for d in (0,3):
            alt=trace[str(i)][str(d)]
            x=measures(alt["probes"],info)
            y=measures(hist[str(j+d)],info)
            for k in x:delta[k+("3" if d else "")]=x[k]-y[k]
        rate=ap.core.adjust(j,64,l.LR)
        extra=trace[str(i)]["0"]["step"][0]-bill["loss"][j]
        delta.update(Rate=rate,Recent=j,Loss=extra,Scaled=extra*rate,Count=1)
        out[i]=delta
    return {k:[v[k] for v in out.values()] for k in out[t.TIES[0]]}
def forecast(coef):
    mat=np.array(list(itertools.product((0,1),repeat=5)),dtype=float)
    return {k:(mat@np.array(v,dtype=float)).tolist() for k,v in coef.items()}
def assets(f):return c.pins([f/"environment.json",f/"scores.json"])
def run(m,s,a):
    import torch
    tic=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    z,data,wt,sig,prev=reference(m,s,a)
    assert not c.dest(1103,m,s,a).exists()
    f=c.folder(1103,m,s,a,job);f.mkdir(exist_ok=False)
    r=br.init(m,s,f,wt)
    assert t.color.initial(r)==prev["initial"]
    ref,alt,probes0,info=prep(q.r.CachedSize(r.tok),z,data,s,a,prev)
    out=train(r,ref,alt,probes0,info)
    coef=effects(out,info)
    put(f/"scores.json",out)
    assert sig==reference(m,s,a)[3]
    put(f/"sealed.json",dict(job=job,sig=sig,hashes=assets(f),info=info,coefficients=coef,
        cost=out["cost"],seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    z,data,wt,sig,prev=reference(m,s,a)
    f=c.folder(1103,m,s,a,job);seal=read(f/"sealed.json")
    assert seal["sig"]==sig and seal["job"]==job and seal["hashes"]==assets(f)
    ref,alt,items,info=prep(q.r.CachedSize(c.get_tokenizer(m)),z,data,s,a,prev)
    assert info==seal["info"]
    scores=read(f/"scores.json")
    coef=effects(scores,info)
    assert set(coef)==set(seal["coefficients"])
    for k,v in coef.items():assert np.allclose(v,seal["coefficients"][k],atol=1e-12,rtol=1e-12)
    l.checkbill(scores["bill"],ref)
    assert scores["bill"]["padded"]==prev["bill"]["padded"]
    offsets={k:float(np.max(np.abs(np.asarray(scores["bill"][k])-prev["bill"][k]))) for k in ("loss","grad")}
    c.certify(f,c.dest(1103,m,s,a),dict(model=m,seed=s,order=a,coefficients=coef,forecasts=forecast(coef),
          design=info,max_abs=offsets,initial=prev["initial"],times=scores["cost"],seconds=seal["seconds"],peak=seal["peak"]),job)
def pre(m,s,a):
    import torch
    from types import SimpleNamespace
    z,data,wt,sig,prev=reference(m,s,a)
    ref,alt,items,info=prep(q.r.CachedSize(c.get_tokenizer(m)),z,data,s,a,prev)
    fake=dict(bill=prev["bill"],reference={},trace={})
    for i,j in info["pairs"]:
        unit={}
        for d in (0,3):
            fake["reference"][str(j+d)]=[[-1.,-1.,0.,0.]]*32
            unit[str(d)]=dict(probes=[[-1.,-2.,1.,0.]]*32,step=[prev["bill"]["loss"][j]+1,1.,100])
        fake["trace"][str(i)]=unit
    coef=effects(fake,info);pred=forecast(coef)
    assert len(pred["X"])==32 and np.allclose(coef["X"],np.log(2)-np.logaddexp(0.,-1.))
    assert np.allclose(pred["Loss"],pred["Count"])
    assert np.allclose(pred["X"],np.array(pred["Count"])*coef["X"][0])
    p=torch.nn.Parameter(torch.ones(6))
    opt=torch.optim.AdamW([p],lr=.2)
    p.sum().backward();opt.step()
    r=SimpleNamespace(params=[p]);buf=snapshot(r,opt)
    p.square().sum().backward();opt.step()
    restore(r,opt,buf)
    assert opt.state[p]["step"]==1
    print("passed",m,a,info["pairs"],info["probes"]["choices"],info["probes"]["tokens"],flush=True)
def lock():
    pins=c.pins([HERE,DOC,Path(st.__file__)])
    values={}
    for m in ("gr8","phi14"):
        s=t.SEED;a="Original"
        z=st.check(1103,m,s,a,pins)
        proof=read(c.dest(1103,m,s,a)/"checked.json")
        f=c.folder(1103,m,s,a,proof["gpu"])
        seal=read(f/"sealed.json")
        assert sha(f/"sealed.json")==proof["sealed"] and seal["hashes"]==assets(f)
        assert z["design"]==seal["info"] and seal["sig"]==reference(m,s,a)[3]
        coef=effects(read(f/"scores.json"),seal["info"])
        assert z["forecasts"]==forecast(coef) and z["coefficients"]==coef
        pins.update(seal["hashes"]);pins.update(c.pins([f/"sealed.json"]))
        values[m]=z
    st.export(st.RESULTS/"1103/locked.json",dict(job=os.environ["SLURM_JOB_ID"],pins=pins,values=values))
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify,"lock":lock}[sys.argv[1]](*sys.argv[2:])

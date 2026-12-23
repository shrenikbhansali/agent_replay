"""Train on complete success logs, optionally replacing strict pairs by a single donor's successes."""
import os,sys,time,sqlite3
from pathlib import Path
import learnmatrix1094 as base
from learnmatrix1094 import rule,mat,color,geo,lang,MODELS,ap,c,l,d,q,t,w,stem,old,br,read,sha,hx,put,ROOT,assess_dialogue
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1099_pre.md"
POLICIES=("Full","Half","Four","Sixteen","All")
def label(a):
    k,teacher,policy=a.split("_")
    assert k in rule.DOMAIN and teacher in MODELS and policy in POLICIES
    return rule.DOMAIN[k],teacher,policy
def context(m,s,a):
    st,teacher,policy=label(a)
    z,data,weights,sig=base.context(m,s,a[0]+"_olmo7")
    assert z["domain"]==st
    sig["arm"]=a
    sig["files"].update(c.pins([HERE,DOC]))
    return z,data,weights,sig
def population(z,data):
    st=z["domain"]
    if st==1094:
        indices=[i for i,(x,j,k,u,v,g) in enumerate(t.grid(data)[::4]) if x["op"]=="Swatch"]
    else:indices=list(range(len(z["design"]["keys"])))
    assert len(indices)==z["groups"][z["task"]]["total"]=={1094:512,1095:256,1096:733}[st]
    assert set(z["groups"][z["task"]]["kept"])<=set(indices)
    return indices
def proposal(z,idx,teacher):
    keys=z["design"]["keys"];marks=z["masks"];st=z["domain"]
    assert set(marks)==set(MODELS)
    choices={};before=[];agreements=0
    for i in idx:
        y=list(map(int,marks[teacher][i]));assert len(y)==4 and set(y)<={0,1}
        before.append(y);agreements+=y[0]+y[3]
        if y not in ([1,0,0,1],[0,1,1,0]):continue
        eligible=[m for m in MODELS if all(a or b for a,b in zip(y,marks[m][i],strict=True))]
        assert teacher not in eligible
        if eligible:choices[i]=min(eligible,key=lambda m:hx(["1099 source",st,teacher,keys[i],m]))
    order=sorted(choices,key=lambda i:hx(["1099 order",st,teacher,keys[i]]))
    n=sum(map(sum,before));stats=z["groups"][z["task"]]["frequencies"][teacher]
    assert stats["match"]==agreements and stats["cross"]==n-agreements
    return before,order,choices,dict(original=n,agree_before=agreements,eligible=len(order),
          strict=stats["masks"].get("1001",0)+stats["masks"].get("0110",0),covered=sum(map(any,before)),source=hx(before))
def allocate(z,idx,teacher,policy):
    before,order,choices,stats=proposal(z,idx,teacher)
    size={"Full":0,"Half":len(order)//2,"Four":4,"Sixteen":16,"All":len(order)}[policy]
    assert size<=len(order) and (size>0 or policy=="Full")
    donor={i:choices[i] for i in order[:size]}
    weights=[];agreements=0;responses=[];same=0
    for i,y in zip(idx,before,strict=True):
        pred=y if i not in donor else [1-a for a in y]
        m=donor.get(i,teacher)
        assert all(not a or b for a,b in zip(pred,z["masks"][m][i],strict=True))
        for pos in ((0,1),(2,3),(0,2),(1,3)):
            assert sum(pred[j] for j in pos)==sum(y[j] for j in pos)
        target=z["design"]["targets"][4*i:4*i+4]
        assert target[0]==target[1]!=target[2]==target[3]
        actual=[x for x,q0 in zip(target,pred,strict=True) if q0]
        assert actual==[x for x,q0 in zip(target,y,strict=True) if q0]
        responses.extend(actual)
        agreements+=pred[0]+pred[3];same+=int(bool(pred[0] or pred[3]))
        weights.append(pred)
    assert len(responses)==stats["original"]==sum(map(sum,weights))
    empty=[j//4 for j in range(0,len(weights),4) if not any(map(any,weights[j:j+4]))]
    assert empty==[j//4 for j in range(0,len(before),4) if not any(map(any,before[j:j+4]))]
    return weights,dict(**stats,changed=size,by_teacher=[[i,m] for i,m in sorted(donor.items())],
      agreement=agreements,assignment=hx(weights),labels=hx(responses),skipped=empty,any_agreement=same)
def units(tk,z,s,data):
    pop=population(z,data);st=z["domain"]
    # Reuse the validated serializers with all requests. The placeholder choice is ignored by every packer.
    name=z["task"]
    plan=dict(kept=pop,n=len(pop),assignment={m:[0]*len(pop) for m in MODELS})
    expanded={**z,"groups":{name:plan}}
    idx=rule.selected(expanded,s)
    pack={1094:base.pack_colors,1095:base.pack_maps,1096:base.pack_dialogue}[st]
    bundle,tests,spec=pack(tk,expanded,s,data)
    common=rule.bank(bundle)
    assert len(idx)==len(bundle)==len(pop)
    return idx,bundle,tests,dict(**common,**spec,n=len(idx),full_order=hx(idx))
def batches(bundle,weights,meta):
    rows=[]
    for j in range(0,len(bundle),4):
        batch=[]
        for item,y in zip(bundle[j:j+4],weights[j:j+4],strict=True):
            for row,wt in zip(item,y,strict=True):batch.append((*row,float(wt)))
        if j//4 in meta["skipped"]:
            assert sum(x[-1] for x in batch)==0
        else:
            assert sum(x[-1] for x in batch)>0
            rows.append(batch)
    cost=l.summarize(rows)
    assert cost["steps"]==(len(bundle)+3)//4-len(meta["skipped"])
    assert cost["mass"]==cost["nonzero"]==meta["original"]
    hist=hx([old.fingerprint(v,True) for v in rows])
    targets=hx([[hx(y) for _,_,y,w0 in v if w0] for v in rows])
    mass=[sum(x[-1] for x in batch) for batch in rows]
    return rows,dict(hist=hist,targets=targets,mass=mass,cost=cost)
def setup(z,a,packed):
    idx,bundle,tests,common=packed
    st,teacher,policy=label(a);assert z["domain"]==st
    weights,meta=allocate(z,idx,teacher,policy)
    rows,fees=batches(bundle,weights,meta)
    if policy!="Full":
        original,first=allocate(z,idx,teacher,"Full")
        initial,orig=batches(bundle,original,first)
        assert orig==fees and first["labels"]==meta["labels"] and first["skipped"]==meta["skipped"]
    return rows,tests,dict(**common,**fees,**meta)
def prep(tk,z,s,a,data):
    return setup(z,a,units(tk,z,s,data))
def assets(f):return old.assets(f)
def run(m,s,a):
    import torch
    st,teacher,policy=label(a)
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    z,data,weights,sig=context(m,s,a)
    assert not c.dest(1099,m,s,a).exists()
    out=c.folder(1099,m,s,a,job);out.mkdir(exist_ok=False)
    eng=br.init(m,s,out,weights)
    start=color.initial(eng)
    rows,tests,meta=prep(q.r.CachedSize(eng.tok),z,s,a,data)
    print(m,s,a,l.summarize(rows),meta["n"],meta["agreement"],start,flush=True)
    t1=time.monotonic()
    bill=l.train(eng,rows)
    ap.core.save(eng,out/"adapter.safetensors")
    t2=time.monotonic()
    raw={}
    if st==1094:
        seq,ids,design,heads,info=tests
        for name,items in seq.items():
            raw[name]=stem.generate(eng,items,ids[name],heads)
            print(name,len(items),round(time.monotonic()-t0,2),flush=True)
    else:
        ev,cap=(tests,geo.CAP) if st==1095 else (tests[0],lang.CAP)
        for k,vec in ev.items():
            raw[k]=l.generate(eng,vec,cap=cap)
            print(k,len(vec),round(time.monotonic()-t0,2),flush=True)
    put(out/"generations.json",raw)
    assert context(m,s,a)[-1]==sig
    put(out/"sealed.json",dict(job=job,sig=sig,hashes=assets(out),steps=hx(rows),initial=start,
          details=meta,bill=bill,seconds=time.monotonic()-t0,train=t2-t1,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    st,teacher,policy=label(a)
    z,data,weights,sig=context(m,s,a)
    out=c.folder(1099,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["job"]==job and seal["sig"]==sig and seal["hashes"]==assets(out)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,tests,meta=prep(tk,z,s,a,data)
    assert seal["details"]==meta and seal["steps"]==hx(rows)
    l.checkbill(seal["bill"],rows)
    body=dict(cost=l.summarize(rows),padded=seal["bill"]["padded"],
       **{k:seal[k] for k in ("details","steps","initial","seconds","train","peak")})
    raw=read(out/"generations.json")
    if st==1094:
        panels,services=stem.evaluate(tk,data,tests,raw)
        w.register(out,1099,job,m,s,a,dict(**body,panels=panels),services)
    elif st==1095:
        panels,images=geo.maps.collect(tk,*data,tests,raw)
        geo.receipt.register(out,1099,job,m,s,a,dict(**body,panels=panels),images)
    else:
        ev,info=tests
        result=dict(**body,model=m,seed=s,arm=a,grades=assess_dialogue(tk,raw,data[0],info),
            inputs={k:sum(map(len,v)) for k,v in ev.items()},outputs={k:sum(map(len,v)) for k,v in raw.items()})
        c.certify(out,c.dest(1099,m,s,a),result,job)
def pre(m,domains="SGD"):
    for k in domains:
        st=rule.DOMAIN[k];s=rule.SEEDS[st];a=k+"_olmo7_Full"
        z,data,weights,sig=context(m,s,a)
        tk=q.r.CachedSize(c.get_tokenizer(m))
        packed=units(tk,z,s,data)
        _,_,check=base.prep(tk,z,s,k+"_olmo7",data)
        assert check["tests"]==packed[3]["tests"]
        for teacher in MODELS:
            rows,tests,meta=setup(z,k+"_"+teacher+"_Full",packed)
            for policy in ("Half","Sixteen"):
                if meta["eligible"]<(2 if policy=="Half" else 16):continue
                second,_,changed=setup(z,k+"_"+teacher+"_"+policy,packed)
                assert changed["changed"] and changed["assignment"]!=meta["assignment"]
            print(m,k,teacher,meta["n"],meta["original"],meta["agreement"],meta["eligible"],meta["skipped"],flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

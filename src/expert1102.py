"""One collector, identical approvals for every retained answer and every previous marginal."""
import sys,os,time,sqlite3
from pathlib import Path
import all1099 as full
from all1099 import base,rule,geo,lang,mat,ap,color,w,old,stem,br,l,c,q,hx,sha,read,put,ROOT,assess_dialogue,MODELS
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1102_pre.md"
TEACHER={"S":"o332","G":"o332","D":"ms24"}
POLICIES=("Match","Cross","Mix","Soft","Loose","M1","M4","M16","C1","C4","C16")
def label(a):
    k,policy=a.split("_")
    assert k in TEACHER and policy in POLICIES
    return rule.DOMAIN[k],TEACHER[k],policy
def raw(z,teacher):
    st=z["domain"]
    if st==1094:
        file=c.dest(1092,teacher,"107801","Grid")/"summary.json"
        cert=file.with_name("checked.json")
        assert read(cert)["summary"]==sha(file)
        assert z["pins"][str(file.relative_to(ROOT))]==sha(file)
        body=read(file)
        texts=[hx(v) if v else "" for v in body["text"]]
        bits=body["panels"]["grid"]["Direct"]["grades"]["approved"]
        assert bits==sum(z["masks"][teacher],[])
    else:
        file=mat.st.RESULTS/str(st)/"verified"/(teacher+".json")
        assert z["pins"][str(file.relative_to(ROOT))]==sha(file)
        body=read(file)
        assert body["design"]==z["design"] and body["labels"]==z["masks"][teacher]
        texts=body["literal"]
    assert len(texts)==len(z["design"]["indices"])
    assert [int(bool(v)) for v in texts]==sum(z["masks"][teacher],[])
    return texts,file
def context(m,s,a):
    st,teacher,policy=label(a)
    z,data,weights,sig=full.context(m,s,a[0]+"_"+teacher+"_Full")
    assert z["domain"]==st
    counts=z["groups"][z["task"]]["frequencies"]
    score={k:v["match"]+v["cross"] for k,v in counts.items()}
    assert score[teacher]>max(v for k,v in score.items() if k!=teacher)
    texts,file=raw(z,teacher)
    sig["arm"]=a;sig["raw"]=hx(texts)
    sig["files"].update(c.pins([HERE,DOC,file]))
    return z,data,weights,sig
def default(z,i,teacher,loose):
    key=z["design"]["keys"][i];bits=z["masks"][teacher][i]
    ok=mat.paired.options(bits)
    if ok and not loose:
        r=min(ok,key=lambda j:hx(["1102 tie",key,j]))
        return [float(j in mat.paired.MATCH[r]) for j in range(4)]
    y=[0.]*4
    for pos in (0,2):
        possible=[j for j in (pos,pos+1) if bits[j]]
        if possible:y[min(possible,key=lambda j:hx(["1102 loose",key,j]))]=1.
    return y
def design(z,idx,teacher,texts):
    bits=z["masks"][teacher];targets=z["design"]["targets"];keys=z["design"]["keys"]
    allfour=[i for i in idx if all(bits[i])]
    avail=[i for i in allfour if texts[4*i:4*i+4]==targets[4*i:4*i+4]]
    avail.sort(key=lambda i:hx(["1102 assigned",z["domain"],keys[i]]))
    nsum=sum(sum(bits[i]) for i in idx)
    keys0=[(i,role) for i in idx for role in (0,1) if any(bits[i][role*2:role*2+2])]
    assert len(set(keys0))==len(keys0)
    assert (len(allfour),nsum,len(keys0))=={1094:(511,2047,1024),1095:(246,1010,510),1096:(326,2167,1245)}[z["domain"]]
    assert len(avail)>200
    return avail,dict(teacher=teacher,n_total=nsum,all_four=len(allfour),eligible=len(avail),rank=hx(avail),
        keys_accepted=len(keys0),covered=sum(any(bits[i]) for i in idx),all_keys=hx(keys0),receipts=hx(texts))
def credits(z,idx,teacher,texts,policy):
    avail,stats=design(z,idx,teacher,texts)
    default_counts={"Match":0,"Cross":len(avail),"Mix":len(avail)//2,"Soft":0,"Loose":0}
    n=default_counts[policy] if policy in default_counts else int(policy[1:])
    selected=set(avail[:n])
    if policy.startswith("C") and policy!="Cross":selected=set(avail)-selected
    flip=set(avail);weights=[];labels=[];actual=[];margins=[];nmatch=0
    bits=z["masks"][teacher]
    for i in idx:
        item=default(z,i,teacher,policy=="Loose")
        if i in flip and policy!="Loose":
            u=.5 if policy=="Soft" else float(i in selected)
            item=[1-u,u,u,1-u]
            assert item[0]+item[2]==item[1]+item[3]==item[0]+item[1]==item[2]+item[3]==1
        assert all(not v or bits[i][j] for j,v in enumerate(item))
        margins.append([item[0]+item[2],item[1]+item[3]])
        for j in (0,2):assert sum(item[j:j+2])==int(any(bits[i][j:j+2]))
        for j,v in enumerate(item):
            if not v:continue
            for r in range(int(2*v)):
                labels.append(z["design"]["targets"][4*i+j]);actual.append(texts[4*i+j])
        nmatch+=item[0]+item[3];weights.append(item)
    assert len(labels)==len(actual)==2*stats["keys_accepted"]
    empty=[j//4 for j in range(0,len(weights),4) if not any(map(any,weights[j:j+4]))]
    return weights,dict(**stats,assignment=hx(weights),labels=hx(labels),prior=hx(margins),literal=hx(actual),
              canonical=sum(a==b for a,b in zip(labels,actual,strict=True))/2,agreement=nmatch,skipped=empty)
def schedule(z,packed,teacher,texts,policy):
    idx,bundle,tests,common=packed
    weights,meta=credits(z,idx,teacher,texts,policy)
    rows=[]
    for j in range(0,len(idx),4):
        batch=[(*row,v) for unit,wt in zip(bundle[j:j+4],weights[j:j+4],strict=True) for row,v in zip(unit,wt,strict=True)]
        if j//4 in meta["skipped"]:assert not sum(v[-1] for v in batch)
        else:
            assert sum(v[-1] for v in batch)>0
            rows.append(batch)
    n=meta["keys_accepted"];cost=l.summarize(rows)
    assert cost["mass"]==n and cost["nonzero"]==n+(2*meta["eligible"] if policy=="Soft" else 0)
    assert cost["steps"]==(len(idx)+3)//4-len(meta["skipped"])
    fees=dict(cost=cost,step_mass=[sum(v[-1] for v in batch) for batch in rows],
         hist=hx([old.fingerprint(batch,True) for batch in rows]),
         retained=hx([[hx(y) for _,x,y,v in batch for _ in range(int(2*v))] for batch in rows]))
    return rows,tests,dict(**common,**meta,**fees)
def compare(x,y,loose):
    for k in ("labels","retained","step_mass","skipped","physical","answers","all_keys","eligible","rank"):
        assert x[k]==y[k],k
    if not loose:
        for k in ("hist","prior","literal","canonical"):assert x[k]==y[k],k
    for k in ("n","inp","out","mass","steps"):assert x["cost"][k]==y["cost"][k]
def prep(tk,z,s,a,data):
    st,teacher,policy=label(a)
    packed=full.units(tk,z,s,data)
    texts,_=raw(z,teacher)
    rows,tests,meta=schedule(z,packed,teacher,texts,policy)
    reference=schedule(z,packed,teacher,texts,"Match")[-1]
    compare(meta,reference,policy=="Loose")
    return rows,tests,meta
def assets(f):return old.assets(f)
def run(m,s,a):
    import torch
    st,teacher,policy=label(a)
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    z,data,weights,sig=context(m,s,a)
    assert not c.dest(1102,m,s,a).exists()
    out=c.folder(1102,m,s,a,job);out.mkdir(exist_ok=False)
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
    out=c.folder(1102,m,s,a,job);seal=read(out/"sealed.json")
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
        w.register(out,1102,job,m,s,a,dict(**body,panels=panels),services)
    elif st==1095:
        panels,images=geo.maps.collect(tk,*data,tests,raw)
        geo.receipt.register(out,1102,job,m,s,a,dict(**body,panels=panels),images)
    else:
        ev,info=tests
        result=dict(**body,model=m,seed=s,arm=a,grades=assess_dialogue(tk,raw,data[0],info),
            inputs={k:sum(map(len,v)) for k,v in ev.items()},outputs={k:sum(map(len,v)) for k,v in raw.items()})
        c.certify(out,c.dest(1102,m,s,a),result,job)
def pre(m,domains="SGD"):
    tk=q.r.CachedSize(c.get_tokenizer(m))
    for k in domains:
        st,teacher,_=label(k+"_Match");s=rule.SEEDS[st]
        z,data,path,sig=context(m,s,k+"_Match")
        packed=full.units(tk,z,s,data)
        texts,_=raw(z,teacher)
        _,_,ref=schedule(z,packed,teacher,texts,"Match")
        for a in POLICIES:
            rows,tests,info=schedule(z,packed,teacher,texts,a)
            compare(info,ref,a=="Loose")
            assert info["tests"]==packed[3]["tests"]
            if a=="Cross":assert ref["agreement"]-info["agreement"]==2*info["eligible"]
        print("passed",m,k,teacher,ref["cost"],ref["eligible"],ref["canonical"],ref["agreement"],ref["skipped"],flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

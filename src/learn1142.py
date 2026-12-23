"""Independent instruction models learn exclusively from successful 1141 trials."""
from pathlib import Path
import sys,os,time,sqlite3
import numpy as np
import plan1142 as p
from plan1142 import v,c,d,q,maps,st,l,ROOT,MODELS,ORDERS,sha,read,hx,SEED
from send1141 import f,br,origin,put,color,receipt
HERE=Path(__file__).resolve()
EXTRA=ROOT/"src/all1143.py"
def parse(n,m,a):
    rule,t,h=a.split("_")
    assert h in ("E","O") and m in MODELS
    if n==1142:assert rule=="Once" and (t,m) in v.PAIRS
    else:assert n==1143 and rule in ("Full","Unit") and (t,m) in v.ADJ
    return rule,t,h
def context(n,m,s,a):
    rule,t,h=parse(n,m,a)
    assert s==SEED
    pins=maps.files(m)
    pins.update(c.pins([HERE,EXTRA,p.LOCK,p.HERE,v.HERE,v.FIVE,*v.DOC,f.HERE,f.u.HERE,
                       origin.HERE,origin.base.HERE,Path(st.__file__),Path(l.__file__)]))
    manifest=read(p.LOCK)
    task,ref=d.checked()
    assert manifest["stream"]==v.streams(task)
    pair={k:st.check(1141,t,s,k,pins) for k in "EO"}
    for k,r in pair.items():
        assert r["stream"]==manifest["stream"]
        for j in ("trained","steps"):assert manifest["checks"][t+k][j]==r[j]
    assert manifest["plan"][t]==p.teacher(pair)
    for k,val in pins.items():
        if k in manifest["pins"]:assert val==manifest["pins"][k],k
    first=read(v.FIVE)["checks"][m]
    device=first["arms"]["E"]["device"]
    assert first["arms"]["O"]["device"]==device
    return task,ref,pair,manifest,dict(model=m,arm=a,teacher=t,treatment=h,seed=s,study=n,files=pins,
          device=device,initial=first["common"]["initial"],bin=manifest["bins"][rule])
def bank(tk,task,once,design,stream):
    seq=d.sequence(task,"practice")
    rows=[];indices=[]
    for i in stream["order"]:
        cells=[stream["attempt"][i]] if once else range(16)
        entries=[]
        for j in cells:
            k=4*i+j//4;o=ORDERS[j%4];r=seq[k]
            assert tuple(r[2:])==divmod(j//4,2)
            prompt=origin.changed(r,"Named",o);y=d.form(d.intended(*r[:3]))
            assert hx(prompt)==design["forms"][o]["prompts"][k] and hx(y)==design["targets"][k]
            entries.append((str(k)+"_"+o,prompt,y,1.))
            indices.append((i,j))
        rows.append(entries)
    tokens=l.tokenize(tk,rows)
    for entries in tokens:
        for k,prompt,y,w in entries:
            parsed=l.answer(tk,y,cap=maps.CAP)
            assert parsed["stopped"] and not parsed["special"]
            assert hx(parsed["text"])==design["targets"][int(k.split("_")[0])]
    assert len(indices)==(256 if once else 4096)
    return tokens,hx(tokens),indices
def assign(m,a,pair,manifest,b):
    rule,t,h=a.split("_")
    spec=manifest["plan"][t][rule]["arms"][h]
    bin0=manifest["bins"][rule];data=pair[h];answers=data["design"]["targets"]
    tokens,physical,indices=b;stream=manifest["stream"]
    weights=spec["weights"];assert hx(weights)==spec["h"]
    steps=[];chosen=[];mass=np.zeros(1024);cursor=0
    for pos,block in enumerate(tokens):
        if pos%bin0==0:steps.append([])
        for key,prompt,resp,_ in block:
            i,j=indices[cursor];cursor+=1
            assert i==stream["order"][pos] and (rule!="Once" or stream["attempt"][i]==j)
            o=ORDERS[j%4];k=4*i+j//4
            assert key==str(k)+"_"+o
            weight=weights[i][j]
            assert 0<=weight<=1
            if weight:
                assert data["selection"][o]["canonical"][k]==answers[k]
                assert data["selection"][o]["literal"][k]
                mass[k]+=weight;chosen.append([key,weight])
            steps[-1].append((key,prompt,resp,weight))
    assert cursor==len(indices)
    assert all(sum(w for _,_,_,w in row)>0 for row in steps)
    cost=l.summarize(steps)
    assert cost["steps"]==256//bin0 and cost["n"]==cursor
    assert cost["nonzero"]==len(chosen)==spec["credited"]
    assert np.isclose(cost["mass"],spec["mass"])
    check=hx([[i,y,round(float(mass[i]),8)] for i,y in enumerate(answers)])
    assert check==spec["answer_identity"]
    return steps,dict(cost=cost,physical=physical,answers=check,retained=hx(chosen))
def prepare(tk,task,ref,pair,manifest,sig):
    a=sig["arm"]
    b=bank(tk,task,a.startswith("Once"),pair["E"]["design"],manifest["stream"])
    rows,info=assign(sig["model"],a,pair,manifest,b)
    ids,ptr,meta=f.prompts(tk,task,"Named")
    return rows,ids,ptr,dict(**info,eval=hx(ids),ptr=hx(ptr),tests=meta)
def run(n,m,s,a):
    import torch
    time0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    v0=context(n,m,s,a);sig=v0[-1]
    assert not c.dest(n,m,s,a).exists()
    out=c.folder(n,m,s,a,job);out.mkdir(exist_ok=False)
    engine=br.init(m,s,out,None);initial=color.initial(engine)
    assert initial==sig["initial"] and read(out/"environment.json")["device"]==sig["device"]
    rows,ids,ptr,info=prepare(q.r.CachedSize(engine.tok),*v0)
    start=time.monotonic();bill=l.train(engine,rows);trained=color.initial(engine);finish=time.monotonic()
    assert trained!=initial
    raw=[]
    for j in range(0,len(ids),1600):
        raw.extend(l.generate(engine,ids[j:j+1600],cap=maps.CAP))
        print(m,a,len(raw),round(time.monotonic()-time0,2),flush=True)
    assert len(raw)==6400
    put(out/"predictions.json",raw);put(out/"pointers.json",ptr)
    assert context(n,m,s,a)[-1]==sig
    put(out/"sealed.json",dict(sig=sig,job=job,hashes=origin.base.assets(out),initial=initial,trained=trained,
        steps=hx(rows),details=info,bill=bill,seconds=time.monotonic()-time0,train=finish-start,
        peak=torch.cuda.max_memory_allocated()),True)
def verify(n,job,m,s,a):
    v0=context(n,m,s,a);sig=v0[-1]
    out=c.folder(n,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["sig"]==sig and seal["hashes"]==origin.base.assets(out) and seal["job"]==job
    assert seal["initial"]==sig["initial"] and read(out/"environment.json")["device"]==sig["device"]
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,ptr,info=prepare(tk,*v0)
    assert info==seal["details"] and seal["steps"]==hx(rows) and ptr==read(out/"pointers.json")
    l.checkbill(seal["bill"],rows)
    raw=read(out/"predictions.json")
    assert len(raw)==len(ids)==6400
    panels,images=origin.base.expand(tk,v0[0],v0[1],raw,ptr)
    body=dict(panels=panels,details=info,padded=seal["bill"]["padded"],
           **{k:seal[k] for k in ("steps","initial","trained","seconds","train")})
    receipt.register(out,n,job,m,s,a,body,images)
def pre(n,m,mode="locked"):
    assert n==1142 and m in MODELS
    maps.files(m)
    tk=q.r.CachedSize(c.get_tokenizer(m));task,ref=d.checked()
    stream=v.streams(task);_,design=v.design(tk,task)
    b={r:bank(tk,task,r,design,stream) for r in (True,False)}
    ids,ptr,meta=f.prompts(tk,task,"Named")
    earlier=read(v.FIVE)["checks"][m]["common"]
    assert hx(ptr)==earlier["indices"] and hx(ids)==earlier["evaluation"] and meta==earlier["prompts"]
    if mode=="test":
        teacher=next(k for k,j in v.ADJ if j==m)
        pair={}
        for h in "EO":
            sel={}
            for k,o in enumerate(ORDERS):
                vals=[bool((j+k+int(h=="E"))%5) for j in range(1024)]
                expected=[y if ok else "" for ok,y in zip(vals,design["targets"],strict=True)]
                sel[o]=dict(labels=np.array(vals,int).reshape(-1,4).tolist(),literal=expected,canonical=expected)
            pair[h]=dict(design=design,stream=stream,selection=sel)
        plan={teacher:p.teacher(pair)}
        manifest=dict(stream=stream,plan=plan,bins={r:p.size(stream,plan,(r,)) for r in p.RULES})
        for rule in p.RULES:
            for h in "EO":
                a=rule+"_"+teacher+"_"+h
                rows,info=assign(m,a,pair,manifest,b[rule=="Once"])
                print("synthetic",m,a,info["cost"],flush=True)
    else:
        assert mode=="locked"
        manifest=read(p.LOCK)
        for rule in p.RULES:
            n=1142 if rule=="Once" else 1143
            for t,j in (v.PAIRS if n==1142 else v.ADJ):
                if j!=m:continue
                fixed={}
                for h in "EO":
                    a=rule+"_"+t+"_"+h
                    _,_,pair,record,sig=context(n,m,SEED,a)
                    assert record==manifest
                    rows,info=assign(m,a,pair,record,b[n==1142])
                    if rule=="Unit":assert fixed.setdefault("labels",info["answers"])==info["answers"]
                    for k in ("n","inp","out","steps"):
                        assert fixed.setdefault(k,info["cost"][k])==info["cost"][k]
    print("passed",m,mode,flush=True)
def cli(n):
    {"pre":pre,"run":run,"verify":verify}[sys.argv[1]](n,*sys.argv[2:])
if __name__=="__main__":cli(1142)


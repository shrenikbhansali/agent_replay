"""Vary the number of exceptional successful records on a fixed pool, with two literal sources."""
import os,sys,time,sqlite3
from pathlib import Path
import inherit1093 as train
from inherit1093 import br,c,q,stem,w,old,paired,d,t,ap,l,ROOT,read,hx,sha,put
DOC=ROOT/"notes/1097_pre.md"
HERE=Path(__file__).resolve()
PANEL=train.PANEL
RATES=(0,1,2,4,8,16,32,64,128,228)
def split(a):
    x=a.split("_")
    assert len(x) in (1,2)
    role=x[0][0];n=int(x[0][1:]);alt=x[1] if len(x)==2 else "First"
    assert alt in ("First","Second","Third","Late","Early")
    assert role in "LR" and n in RATES and a.startswith(role+str(n))
    assert n or alt=="First"
    return role,n,alt
def context(m,s,a):
    role,n,alt=split(a);assert 107301<=int(s)<=107309 and m in w.MODELS
    f,data,counts,meta,files=paired.obtain()
    full=paired.st.RESULTS/"1092/primary.json";raw=full.with_name("raw.json")
    z=read(full);assert z["records"]==data and z["counts"]==counts and z["pins"]==files
    result=read(raw)
    assert all(sha(ROOT/k)==v for k,v in result["pins"].items())
    v=result["results"]["Swatch_changed"]
    assert v["n"]==v["same"]==v["same_suffix"]==v["canonical"]==v["unique"]==914
    select=[r for r in data if r["op"]=="Swatch" and r["choice"]==[0,1]]
    assert len(select)==457 and all(r["literal"] for r in select)
    for rec in select:
        for response,entry in zip(rec["targets"],rec["traces"],strict=True):
            assert hx(response)==entry[1]==entry[2]
    files.update(w.files(m))
    files.update(c.pins([HERE,DOC,train.HERE,train.DOC,old.HERE,old.DOC,full,raw,Path(ap.core.__file__),Path(l.__file__)]))
    return f,select,dict(model=m,seed=s,arm=a,files=files)
def encode(tk,f):
    seq={n:[r for r in d.sequence(f["groups"],n) if r[0]["op"]=="Swatch"] for n in PANEL}
    assert all(len(v)==800 for v in seq.values())
    ids,design=w.encode_direct(tk,seq);heads=stem.headers(tk);info={}
    for name,items in seq.items():
        prefix,rows=stem.plan(tk,items,ids[name],heads)
        info[name]=dict(prefixed=hx(rows),stem=hx(prefix),n=sum(map(len,prefix)))
    return seq,ids,design,heads,info
def order(mat,alt):
    data=mat[0]
    keys=[r["key"] for r in data]
    assert len(keys)==len(set(keys))==457
    if alt=="Early":return keys
    if alt=="Late":return keys[::-1]
    return sorted(keys,key=lambda k:hx(["1097 dose",alt,k]))
def steps(mat,a):
    role,n,alt=split(a)
    rank=order(mat,alt)
    diff=set(rank[:n])
    chosen=diff if role=="L" else set(rank)-diff
    data,bundle,_,common=mat
    rows,info=train.schedule((data,bundle,chosen,common),"Blend")
    flat=[x[-1] for row in rows for x in row]
    assert info["conversions"]==len(chosen)==(n if role=="L" else 457-n)
    for i,r in enumerate(data):
        cur=flat[4*i:4*i+4]
        donor=int(r["key"] in chosen)
        assert donor==r["choice"][donor]
        assert [j for j,m in enumerate(cur) if m]==list(paired.MATCH[r["choice"][donor]])
        assert sum(cur)==2 and len(r["traces"])==2
    info.update(role=role,exceptions=n,draw=alt,rank=hx(rank),
        sources=hx([r["key"] in chosen for r in data]),objects_changed=len(set(r["object"] for r in data if r["key"] in diff)),
        indices=[i for i,r in enumerate(data) if r["key"] in diff])
    return rows,info
def prep(tk,f,data,s,a):
    mat=train.prepare(tk,f,data,s,"Swatch")
    rows,info=steps(mat,a)
    _,ref=steps(mat,"L0")
    assert all(info[k]==ref[k] for k in ("physical","hist","answers","selected","targets","approvals","weights") if k in ref)
    tests=encode(tk,f)
    return rows,dict(**info,tests=tests[2],prefix=tests[4]),tests
def assets(f):return train.assets(f)
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    f,data,sig=context(m,s,a);assert not c.dest(1097,m,s,a).exists()
    out=c.folder(1097,m,s,a,job);out.mkdir(exist_ok=False)
    eng=br.init(m,s,out,None)
    start=train.initial(eng)
    rows,info,tests=prep(q.r.CachedSize(eng.tok),f,data,s,a)
    print(m,s,a,l.summarize(rows),info["conversions"],start,flush=True)
    t1=time.monotonic();bill=l.train(eng,rows)
    ap.core.save(eng,out/"adapter.safetensors");t2=time.monotonic()
    seq,ids,design,heads,extra=tests;raw={}
    for n in PANEL:
        raw[n]=stem.generate(eng,seq[n],ids[n],heads)
        print(n,len(raw[n]),round(time.monotonic()-t0,2),flush=True)
    put(out/"generations.json",raw)
    assert context(m,s,a)[-1]==sig
    put(out/"sealed.json",dict(job=job,sig=sig,hashes=assets(out),steps=hx(rows),initial=start,details=info,bill=bill,
            seconds=time.monotonic()-t0,train=t2-t1,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    f,data,sig=context(m,s,a)
    out=c.folder(1097,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["job"]==job and seal["sig"]==sig and seal["hashes"]==assets(out)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,info,tests=prep(tk,f,data,s,a)
    assert seal["details"]==info and seal["steps"]==hx(rows)
    l.checkbill(seal["bill"],rows)
    panels,services=stem.evaluate(tk,f,tests,read(out/"generations.json"))
    body=dict(cost=l.summarize(rows),padded=seal["bill"]["padded"],panels=panels,
        **{k:seal[k] for k in ("details","steps","initial","seconds","train","peak")})
    w.register(out,1097,job,m,s,a,body,services)
def pre(m,s="107301"):
    f,data,sig=context(m,s,"L0")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    mat=train.prepare(tk,f,data,s,"Swatch")
    same={}
    for a in ("L0","R0","L1","R4","L16","R16","L64","R64","L228","R16_Second","L16_Late"):
        rows,info=steps(mat,a)
        for k in ("physical","hist","answers","selected","targets","approvals"):assert same.setdefault(k,info[k])==info[k]
    rows,info,tests=prep(tk,f,data,s,"R16")
    dest=c.dest(1078,m,"107801","Stem")
    check=read(dest/"checked.json");folder=c.folder(1078,m,"107801","Stem",check["gpu"])
    assert sha(dest/"summary.json")==check["summary"]
    prior=read(dest/"summary.json");orig=read(folder/"generations.json")
    idx=[j for j,r in enumerate(d.sequence(f["groups"],"test")) if r[0]["op"]=="Swatch"]
    panels,services=stem.evaluate(tk,f,tests,{n:[orig[n][j] for j in idx] for n in PANEL})
    for n in PANEL:
        tab=panels[n]["Direct"];base=prior["panels"][n]["Direct"]
        for k in ("transactions","budget"):assert tab[k]==[base[k][j] for j in idx]
        for k,v in tab["grades"].items():assert v==[base["grades"][k][j] for j in idx]
    print("passed",m,s,l.summarize(rows),info["objects"],info["indices"],flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

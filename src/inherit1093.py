"""A fixed stock student and two distinct logs of the same approved service records."""
import os,sys,sqlite3,time,tempfile,hashlib
from collections import Counter
from pathlib import Path
import common1092 as paired
from common1092 import t,stem,w,c,d,ROOT,hx,sha,read
from repeat1080 import l,br,old,q,ap,CAP,put
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1093_pre.md"
STYLES=("Left","Right","Blend","Soft")
SUBSETS=("Swatch","Joint","Strict","Window","Literal")
PANEL=("test","word")
def decode(a):
    sub,policy=a.split("_")
    assert sub in SUBSETS and policy in STYLES
    return sub,policy
def context(m,s,a):
    sub,policy=decode(a)
    assert m in w.MODELS and 107301<=int(s)<=107309
    f,records,counts,meta,src=paired.obtain()
    src.update({**w.files(m),**c.pins([HERE,DOC,old.HERE,old.DOC,Path(l.__file__),Path(ap.core.__file__)])})
    return f,records,dict(arm=a,model=m,seed=s,pair=counts,files=src)
def include(r,sub):
    if sub=="Joint":return True
    if sub=="Strict":return r["op"]=="Swatch" and r["strict"]
    if sub=="Literal":return r["op"]=="Swatch" and r["literal"]
    return sub==r["op"]
def select(records,sub,s):
    valid=[r for r in records if include(r,sub)]
    return sorted(valid,key=lambda r:hx(["1093 training",s,r["key"]]))
def choices(records):
    diff=sorted([r["key"] for r in records if r["choice"][0]!=r["choice"][1]],key=lambda k:hx(["1093 split",k]))
    return set(diff[:len(diff)//2])
def fraction(r,policy,chosen):
    a,b=r["choice"]
    if policy=="Blend":return float(b if r["key"] in chosen else a)
    if policy=="Soft":return (a+b)*.5
    return float(a if policy=="Left" else b)
def prepare(tk,f,records,s,sub):
    data=select(records,sub,s);n=len(data)
    assert n>0
    items=t.grid(f)
    table=[v for r in data for v in items[r["idx"]:r["idx"]+4]]
    ids,design=w.encode_direct(tk,{"practice":table})
    heads=stem.headers(tk)
    targets=[]
    for r in data:
        p=r["op"]+' {"'
        for k in r["targets"]:
            assert k.startswith(p)
            targets.append(k[len(p):])
    encoded=tk(targets,add_special_tokens=False).input_ids
    assert len(encoded)==len(data)*2
    bundle=[]
    support=set()
    for i,r in enumerate(data):
        opts=[];op=r["op"];start=heads[op]
        for j,(cur,prev) in enumerate(d.PROFILES):
            t0=table[4*i+j]
            assert r["targets"][cur]==d.truth(*t0) and t0[3:5]==(cur,prev)
            pi=ids["practice"][4*i+j]+start
            suffix=encoded[2*i+cur]+[tk.eos_token_id]
            assert 1<len(suffix) and len(suffix)+len(start)<CAP and len(pi+suffix)<4096
            assert w.valid(tk,op,start+suffix)==f["records"][r["traces"][cur][0]]["parameters"]
            key=hx([r["key"],cur,prev])
            assert key not in support
            support.add(key)
            opts.append((key,pi,suffix))
        assert opts[0][2]==opts[1][2] and opts[2][2]==opts[3][2]
        assert Counter(opts[0][1]+opts[3][1])==Counter(opts[1][1]+opts[2][1])
        bundle.append(opts)
    assert len(support)==4*n
    common=dict(subset=sub,n=n,objects=len(set(r["object"] for r in data)),selected=hx(data),
        approvals=hx([r["traces"] for r in data]),design=design,physical=hx(bundle),
        targets=hx([[v[0][2],v[2][2]] for v in bundle]),
        patterns=dict(Counter("".join(map(str,r["choice"])) for r in data)),
        operations=dict(Counter(r["op"] for r in data)),changed=sum(r["choice"][0]!=r["choice"][1] for r in data))
    return data,bundle,choices(data),common
def schedule(pack,policy):
    assert policy in STYLES
    data,bundle,chosen,common=pack
    steps=[];masses=[]
    for i,(r,opts) in enumerate(zip(data,bundle,strict=True)):
        if i%4==0:steps.append([])
        x=fraction(r,policy,chosen)
        weights=[1-x,x,x,1-x]
        if policy in ("Left","Right"):assert x==r["choice"][int(policy=="Right")]
        if x==.5:assert set(r["choice"])=={0,1}
        else:assert x in r["choice"]
        masses.append(x)
        for value,wt in zip(opts,weights,strict=True):
            steps[-1].append((*value,wt))
    n=len(data);cost=l.summarize(steps)
    assert cost["steps"]==(n+3)//4 and cost["n"]==4*n and cost["mass"]==2*n
    assert cost["nonzero"]==2*n+(2*common["changed"] if policy=="Soft" else 0)
    info=dict(**common,credit=hx(masses),conversions=sum(masses),
        share=sum(masses)/n,hist=hx([old.fingerprint(batch,True) for batch in steps]),
        answers=hx([[hx(v) for _,_,v,z in step if z for _ in range(round(2*z))] for step in steps]))
    return steps,info
def prep(tk,f,records,s,a):
    sub,policy=decode(a)
    mat=prepare(tk,f,records,s,sub)
    steps,info=schedule(mat,policy)
    for k in STYLES:
        _,z=schedule(mat,k)
        assert set(info)==set(z)
        for key in info:
            if key not in ("credit","conversions","share"):assert info[key]==z[key],key
    tests=stem.encode(tk,f,PANEL)
    return steps,dict(**info,tests=tests[2],prefix=tests[4]),tests
def initial(eng):
    import torch
    p=hashlib.sha256()
    for name,v in sorted(eng.net.named_parameters(),key=lambda x:x[0]):
        if not v.requires_grad:continue
        p.update(repr((name,tuple(v.shape),str(v.dtype))).encode())
        p.update(v.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    assert p.hexdigest()!=hashlib.sha256().hexdigest()
    return p.hexdigest()
def assets(f):return old.assets(f)
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    f,records,sig=context(m,s,a)
    assert not c.dest(1093,m,s,a).exists()
    out=c.folder(1093,m,s,a,job);out.mkdir(exist_ok=False)
    eng=br.init(m,s,out,None);before=initial(eng)
    steps,info,pack=prep(q.r.CachedSize(eng.tok),f,records,s,a)
    print(m,s,a,l.summarize(steps),info["patterns"],before,flush=True)
    begin=time.monotonic()
    bill=l.train(eng,steps)
    ap.core.save(eng,out/"adapter.safetensors")
    t1=time.monotonic()
    seq,ids,design,heads,parts=pack
    raw={}
    for name in PANEL:
        raw[name]=stem.generate(eng,seq[name],ids[name],heads)
        print(name,len(raw[name]),sum(map(len,raw[name])),round(time.monotonic()-t0,1),flush=True)
    put(out/"generations.json",raw)
    assert sig==context(m,s,a)[-1]
    put(out/"sealed.json",dict(job=job,sig=sig,hashes=assets(out),steps=hx(steps),initial=before,details=info,bill=bill,
        seconds=time.monotonic()-t0,train=t1-begin,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    f,records,sig=context(m,s,a)
    out=c.folder(1093,m,s,a,job);z=read(out/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(out)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    steps,info,pack=prep(tk,f,records,s,a)
    assert z["details"]==info and z["steps"]==hx(steps)
    l.checkbill(z["bill"],steps)
    panels,services=stem.evaluate(tk,f,pack,read(out/"generations.json"))
    body={k:z[k] for k in ("train","seconds","initial","details","peak")}
    w.register(out,1093,job,m,s,a,dict(**body,panels=panels,cost=l.summarize(steps),padded=z["bill"]["padded"]),services)
def pre(m,s="107301"):
    f,records,sig=context(m,s,"Swatch_Left")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    for sub in SUBSETS:
        if not select(records,sub,s):
            print("empty",m,s,sub,flush=True)
            continue
        if sub=="Swatch":
            rows,meta,pack=prep(tk,f,records,s,"Swatch_Left")
            path=c.dest(1078,m,"107801","Stem")
            prev=read(path/"summary.json");proof=read(path/"checked.json")
            assert sha(path/"summary.json")==proof["summary"]
            folder=c.folder(1078,m,"107801","Stem",proof["gpu"])
            raw=read(folder/"generations.json")
            panels,services=stem.evaluate(tk,f,pack,{n:raw[n] for n in PANEL})
            assert all(panels[n]==prev["panels"][n] for n in PANEL)
            with tempfile.TemporaryDirectory(dir=ROOT/"runs") as tmp:w.receipt(Path(tmp),dict(panels=panels),services)
        else:
            mat=prepare(tk,f,records,s,sub)
            checks={}
            for k in STYLES:
                rows,meta=schedule(mat,k)
                for name in ("physical","hist","targets","answers"):
                    assert checks.setdefault(name,meta[name])==meta[name]
        print(m,s,sub,meta["n"],meta["patterns"],meta["changed"],l.summarize(rows),flush=True)
    print("passed",m,s,flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

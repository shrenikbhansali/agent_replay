"""A second wave of agent-generated proposals after three fixed approved histories."""
import os,sys,time,sqlite3
from pathlib import Path
import language1115 as origin
import single1106 as t
from single1106 import c,br,geo,sha,put,read,hx,color,ROOT,q,l,ap,st
from prior1067 import d,maps,receipt,server
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1117_pre.md"
CHANGE=ROOT/"notes/1118_pre.md"
SEED=origin.S
ARMS=("Min","One","Coin")
def context(m,s,a):
    assert s==SEED and a=="Wave"
    pins=c.pins([HERE,DOC,CHANGE,t.HERE,t.DOC,origin.HERE,origin.REFERENCE,Path(st.__file__),Path(l.__file__)])
    files={};hashes={};jobs={}
    task,ref,_,sig0=origin.context(m,s,"Min")
    for v in ARMS:
        _,_,folder,sig=origin.context(m,s,v)
        pins.update(sig["files"]);jobs[v]=sig["origin"]
        files[v]=folder/"adapter.safetensors"
        hashes[v]=sha(files[v])
    assert len(set(hashes.values()))==len(ARMS)
    return task,ref,files,dict(model=m,arm=a,seed=s,files=pins,parents=jobs,adapters=hashes)
def design(tk,task):
    assert len(task["wave"])==128
    keys=[q0["key"] for q0 in task["wave"]]
    assert len(set(keys))==128 and all(not u["dual"] for u in task["wave"])
    for k in ("teach","practice","Dual","Single"):
        assert set(keys).isdisjoint({x["key"] for x in task[k]})
    ids,meta=maps.encode(tk,task,("wave",))
    seq=d.sequence(task,"wave")
    assert len(seq)==512 and [cr*2+pr for x,w,cr,pr in seq]==list(range(4))*128
    expected=[d.form(d.intended(x,w,cr)) for x,w,cr,pr in seq]
    assert all(expected[i]==expected[i+1]!=expected[i+2]==expected[i+3] for i in range(0,512,4))
    assert all(w==0 for x,w,cr,pr in seq)
    return ids,dict(keys=keys,inputs=meta["wave"],targets=list(map(hx,expected)),n=len(expected))
def selections(tk,task,answers,panel):
    labels=panel["grades"]["exact"]
    ids=[];canonical=[];n=0
    assert len(answers)==512 and len(labels)==128
    for j,((x,w,cur,prev),tokens) in enumerate(zip(d.sequence(task,"wave"),answers,strict=True)):
        v=maps.valid(tk,tokens);ex=d.intended(x,w,cur)
        success=bool(labels[j//4][j%4])
        assert success==(v==ex)
        assert panel["transactions"][j]==server.signature(cur,v)
        if success:
            assert panel["grades"]["pixel"][j//4][j%4]==1 and tokens[-1]==tk.eos_token_id
            raw=l.answer(tk,tokens,cap=maps.CAP)
            assert raw["stopped"] and not raw["special"]
            cand=raw["text"];truth=d.form(ex)
            ids.append(hx(cand));canonical.append(hx(truth));n+=int(cand!=truth)
        else:ids.append("");canonical.append("")
    assert hx(answers)==panel["outputs"]
    return dict(labels=labels,n=sum(map(sum,labels)),literal=ids,canonical=canonical,changed=n)
def assets(folder):return maps.assets(folder,False)
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];tic=time.monotonic()
    task,ref,files,sig=context(m,s,a)
    assert not c.dest(1117,m,s,a).exists()
    out=c.folder(1117,m,s,a,job);out.mkdir(exist_ok=False)
    r=br.init(m,s,out,files["Min"])
    tk=q.r.CachedSize(r.tok);ids,info=design(tk,task)
    raw={};initial={};timing={}
    first=color.initial(r)
    for v in ARMS:
        start=time.monotonic();ap.core.loadweights(r,files[v])
        initial[v]=color.initial(r)
        if v=="Min":assert initial[v]==first
        raw[v]=l.generate(r,ids["wave"],cap=maps.CAP)
        assert len(raw[v])==512 and color.initial(r)==initial[v]
        timing[v]=time.monotonic()-start
        print(m,v,initial[v],round(timing[v],2),flush=True)
    assert len(set(initial.values()))==len(ARMS)
    put(out/"generations.json",raw)
    assert context(m,s,a)[3]==sig
    put(out/"sealed.json",dict(job=job,sig=sig,hashes=assets(out),design=info,initial=initial,time=timing,
        seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    task,ref,files,sig=context(m,s,a)
    out=c.folder(1117,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["sig"]==sig and seal["job"]==job and assets(out)==seal["hashes"]
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,info=design(tk,task)
    assert info==seal["design"] and len(set(seal["initial"].values()))==3
    raw=read(out/"generations.json");assert set(raw)==set(ARMS)
    panels={};selection={};images={}
    for key in ARMS:
        tab,render=maps.collect(tk,task,ref,ids,dict(wave=raw[key]))
        for k,value in render.items():assert images.setdefault(k,value)==value
        panels[key]=tab["wave"]
        selection[key]=selections(tk,task,raw[key],panels[key])
        print(m,key,selection[key]["n"],selection[key]["changed"],flush=True)
    body=dict(design=info,panels=panels,selection=selection,initial=seal["initial"],seconds=seal["seconds"],times=seal["time"])
    receipt.register(out,1117,job,m,s,a,body,images)
def history(m,tk=None):
    s=SEED;a="Wave"
    task,ref,files,sig=context(m,s,a)
    pins=sig["files"].copy()
    z=st.check(1117,m,s,a,pins)
    proof=read(c.dest(1117,m,s,a)/"checked.json")
    out=c.folder(1117,m,s,a,proof["gpu"]);label=out/"sealed.json";seal=read(label)
    assert proof["registration"]==c.pins([receipt.HERE,receipt.DOC])
    assert proof["sealed"]==sha(label) and seal["sig"]==sig and seal["job"]==proof["gpu"]
    assert assets(out)==seal["hashes"] and seal["initial"]==z["initial"] and seal["design"]==z["design"]
    path=out/("executed_"+proof["cpu"]+".json")
    assert proof["executed"]==z["executed"]==c.pins([path])
    pins.update(proof["registration"]);pins.update(seal["hashes"]);pins.update(c.pins([label,path]))
    if tk is not None:
        ids,info=design(tk,task);assert info==z["design"]
        answers=read(out/"generations.json");images=read(path)
        assert len(images)==z["calls"] and set(images)=={v for info in z["panels"].values() for v in info["transactions"] if v}
        for a in ARMS:
            assert selections(tk,task,answers[a],z["panels"][a])==z["selection"][a]
            for i,(item,w,cur,prev) in enumerate(d.sequence(task,"wave")):
                params=maps.valid(tk,answers[a][i]);metrics=server.scores(item,w,cur,prev,params,images,ref)
                assert all(z["panels"][a]["grades"][key][i//4][i%4]==val for key,val in metrics.items())
    return task,ref,files,z,pins
def pre(m):
    task,ref,files,sig=context(m,SEED,"Wave")
    tk=q.r.CachedSize(c.get_tokenizer(m));ids,info=design(tk,task)
    seq=d.sequence(task,"wave")
    y=[d.intended(x,w,cur) for x,w,cur,prev in seq]
    raw=[tk.encode(d.form(v),add_special_tokens=False)+[tk.eos_token_id] for v in y]
    tabs,render=maps.collect(tk,task,ref,ids,dict(wave=raw))
    a=selections(tk,task,raw,tabs["wave"])
    assert a["n"]==512 and a["changed"]==0 and a["literal"]==info["targets"]
    print("passed",m,info["inputs"],len(render),flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

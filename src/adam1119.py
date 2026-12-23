"""A matched intervention on the state of AdamW at the sole changed update."""
import sys,os,hashlib,copy,time,sqlite3
from pathlib import Path
import numpy as np
import forecast1108 as t
from forecast1108 import g,c,br,sha,read,hx,put,q,l,ap,ROOT,color,sense,st
from census1107 import SEED,geo
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1119_pre.md"
CODES=("AA","AO","OA","OO")
ARMS=("A","O")+CODES
PROBE=(18,19,21,28,63)
def context(m,s,a):
    assert a=="Adam" and s==SEED
    z,data,w,sig,texts,units=g.context(m,s,"P00")
    ck=c.dest(1107,m,s,"P00")/"checked.json";cert=read(ck)
    root=c.folder(1107,m,s,"P00",cert["gpu"]);path=root/"sealed.json"
    assert cert["sealed"]==sha(path)
    source=read(path)
    assert source["sig"]==sig and source["hashes"]==g.assets(root)
    assert source["job"]==cert["gpu"] and sig["block"]==[-1,107,-1,107]
    pins=c.pins([HERE,DOC,ck,path,t.HERE,t.DOC,t.b.HERE,t.b.DOC,sense.HERE,sense.DOC])
    sig={**sig,"arm":a,"study":1119,"files":{**sig["files"],**pins}}
    return z,data,w,sig,texts,units,source

def prepare(tk,z,data,texts,units,source):
    u,ref,tests,checks=g.prepare(tk,z,texts,data,SEED)
    assert checks==source["checks"] and len(ref)==63
    rows={};history={}
    for word,i in (("A",-1),("O",107)):
        rows[word],history[word]=g.steps(z,texts,u,SEED,ref,checks,units[i])
    assert [j+1 for j in range(63) if rows["A"][j]!=rows["O"][j]]==[18]
    assert all(x["steps"]==history[y]["steps"] for x,y in zip(source["fits"],"AOAO",strict=True))
    lookup=dict(zip(g.rule.selected(z,SEED),u,strict=True))
    probes,meta=t.probes(z,data,lookup)
    assert 107 not in meta["choices"]
    design=dict(common=checks,probes=meta,steps=history,prefix=hx(ref[:17]),suffix=hx(ref[18:]))
    return rows,tests,probes,design

def fingerprint(opt):
    import torch
    state=opt.state_dict()
    groups=state["param_groups"]
    assert len(groups)==1 and set(groups[0]["params"])==set(state["state"])
    assert tuple(groups[0]["betas"])==(.9,.999) and groups[0]["weight_decay"]==.01
    counts=[];parts={}
    for key in ("exp_avg","exp_avg_sq"):
        h=hashlib.sha256()
        for i,w in sorted(state["state"].items()):
            assert set(w)=={"exp_avg","exp_avg_sq","step"}
            counts.append(int(w["step"].item()))
            x=w[key].detach()
            h.update(repr((i,key,tuple(x.shape),str(x.dtype))).encode())
            h.update(x.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        parts[key]=h.hexdigest()
    assert min(counts)==max(counts)
    return dict(n=min(counts),groups=hx(groups),**parts)

def identity(r,opt):
    return dict(weights=color.initial(r),moments=fingerprint(opt))

def transfer(r,opt,buf,ids,code):
    import torch
    w,m=code
    # A load may alias source optimizer tensors. Never reuse mutable state.
    t.restore(r,opt,(buf[w][0],copy.deepcopy(buf[m][1])))
    state=identity(r,opt)
    assert state==dict(weights=ids[w]["weights"],moments=ids[m]["moments"])
    assert all(p.grad is None for p in r.params)
    return state

def bill(rows,events):
    assert len(rows)==len(events)
    return dict(**l.summarize(rows),lr=l.LR,loss=[x[0] for x in events],grad=[x[1] for x in events],
                padded=sum(x[2] for x in events))

def generate(r,tests):
    import torch
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        r.net.eval()
        y=l.generate(r,tests,cap=geo.CAP)
        assert len(y)==1600
        r.net.train()
    return y

def audit(history,raw,source,design,rows):
    assert set(history)==set(raw)==set(ARMS)
    for code,h in history.items():
        assert h["outputs"]==hx(raw[code]) and len(raw[code])==1600
        v=rows[code[0]][:18] if len(code)==1 else rows[code[0]]
        l.checkbill(h["bill"],v)
        assert h["bill"]["lr"]==l.LR
        assert set(map(int,h["probes"]))==set(PROBE[:1] if len(code)==1 else PROBE)
        for sample in h["probes"].values():t.measures(sample,design)
        assert h["end"]["moments"]["n"]==len(v) and len(h["end"]["weights"])==64
    for field in ("weights","moments"):
        assert history["A"]["end"][field]!=history["O"]["end"][field]
    assert history["A"]["end"]["moments"]["groups"]==history["O"]["end"]["moments"]["groups"]
    for k in ("loss","grad"):
        assert history["A"]["bill"][k][:17]==history["O"]["bill"][k][:17]
    for code in CODES:
        w,m=code;h=history[code];v=history[w]
        assert h["cut"]==dict(weights=v["end"]["weights"],moments=history[m]["end"]["moments"])
        assert h["probes"]["18"]==v["probes"]["18"]
        for k in ("loss","grad"):
            assert h["bill"][k][:18]==v["bill"][k]
        assert h["bill"]["padded"]==source["fits"][0]["bill"]["padded"]
        if w==m:
            for prior in source["fits"][int(m=="O")::2]:
                assert h["end"]["weights"]==prior["trained"]
                assert h["outputs"]==prior["outputs"] and h["bill"]==prior["bill"]
    # The first common loss and gradient norm are measured before AdamW acts.
    for w in "AO":
        for k in ("loss","grad"):
            assert history[w+"A"]["bill"][k][18]==history[w+"O"]["bill"][k][18]
    return True

def execute(r,rows,tests,items,design,source):
    import torch
    r.opt=None;r.net.train()
    opt=torch.optim.AdamW(r.params,lr=l.LR,weight_decay=.01,fused=True)
    buf={};ids={};h={};raw={};start=time.monotonic()
    prefix=[t.step(r,opt,rows["A"][j],j) for j in range(17)]
    pre=t.snapshot(r,opt)
    cut=identity(r,opt)
    traces={}
    for x in "AO":
        t.restore(r,opt,(pre[0],copy.deepcopy(pre[1])))
        assert identity(r,opt)==cut
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            traces[x]=prefix+[t.step(r,opt,rows[x][17],17)]
            opt.zero_grad(set_to_none=True)
            buf[x]=t.snapshot(r,opt);ids[x]=identity(r,opt)
            scores={"18":sense.measure(r,items)}
            raw[x]=generate(r,tests)
            h[x]=dict(bill=bill(rows[x][:18],traces[x]),end=ids[x],outputs=hx(raw[x]),probes=scores)
            assert identity(r,opt)==ids[x]
            print(x,h[x]["outputs"],round(time.monotonic()-start,1),flush=True)
    del pre
    for code in CODES:
        w,m=code
        change=transfer(r,opt,buf,ids,code)
        stats=list(traces[w])
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            scores={"18":sense.measure(r,items)}
            for j in range(18,63):
                stats.append(t.step(r,opt,rows[w][j],j))
                if j+1 in PROBE:scores[str(j+1)]=sense.measure(r,items)
            opt.zero_grad(set_to_none=True)
            final=identity(r,opt)
            raw[code]=generate(r,tests)
            h[code]=dict(cut=change,bill=bill(rows[w],stats),end=final,outputs=hx(raw[code]),probes=scores)
            print(code,h[code]["outputs"],round(time.monotonic()-start,1),flush=True)
    audit(h,raw,source,design,rows)
    return raw,h,cut

def assets(f):
    return c.pins([f/"environment.json",f/"generations.json",f/"training.json"])
def run(m,s,a):
    import torch
    tic=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    z,data,w,sig,texts,units,source=context(m,s,a)
    assert not c.dest(1119,m,s,a).exists()
    root=c.folder(1119,m,s,a,job);root.mkdir(exist_ok=False)
    r=br.init(m,s,root,w)
    assert color.initial(r)==source["initial"]
    rows,tests,probes,design=prepare(q.r.CachedSize(r.tok),z,data,texts,units,source)
    raw,h,prefix=execute(r,rows,tests,probes,design,source)
    put(root/"training.json",h)
    put(root/"generations.json",raw)
    assert context(m,s,a)[3]==sig
    put(root/"sealed.json",dict(job=job,sig=sig,design=design,hashes=assets(root),initial=source["initial"],
          prefix=prefix,seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    z,data,w,sig,texts,units,source=context(m,s,a)
    root=c.folder(1119,m,s,a,job);seal=read(root/"sealed.json")
    assert seal["sig"]==sig and seal["job"]==job and seal["hashes"]==assets(root)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,tests,probes,design=prepare(tk,z,data,texts,units,source)
    assert seal["design"]==design and seal["initial"]==source["initial"]
    assert seal["prefix"]["moments"]["n"]==17
    raw=read(root/"generations.json");h=read(root/"training.json")
    audit(h,raw,source,design,rows)
    panels={};done={};pref={};final={}
    for label in ARMS:
        p,r=geo.maps.collect(tk,*data,{"Dual":tests},{"Dual":raw[label]})
        panels[label]=p["Dual"]
        for k,v in r.items():assert done.setdefault(k,v)==v
        pref[label]={j:t.measures(val,design) for j,val in h[label]["probes"].items()}
        final[label]=h[label]["end"]
    tx=geo.receipt.save(root,dict(panels=panels),done)
    body=dict(model=m,seed=s,arm=a,design=design,initial=seal["initial"],prefix=seal["prefix"],final=final,
        seconds=seal["seconds"],peak=seal["peak"],panels=panels,pref=pref,calls=len(done),executed=tx)
    c.certify(root,c.dest(1119,m,s,a),body,job,dict(executed=tx))
def pre(m):
    import torch
    from types import SimpleNamespace
    z,data,w,sig,texts,units,source=context(m,SEED,"Adam")
    rows,tests,probes,design=prepare(q.r.CachedSize(c.get_tokenizer(m)),z,data,texts,units,source)
    r=SimpleNamespace(net=torch.nn.Linear(2,1))
    r.params=list(r.net.parameters())
    opt=torch.optim.AdamW(r.params,lr=l.LR,weight_decay=.01)
    def toy(x):
        opt.zero_grad(set_to_none=True)
        r.net(torch.tensor([[x,.1]])).sum().backward()
        opt.step();opt.zero_grad(set_to_none=True)
    for j in range(17):toy(.05)
    buf={};ids={};save=t.snapshot(r,opt)
    for k,v in (("A",4.),("O",-1.)):
        t.restore(r,opt,copy.deepcopy(save));toy(v)
        ids[k]=identity(r,opt);buf[k]=t.snapshot(r,opt)
    assert ids["A"]["weights"]!=ids["O"]["weights"]
    assert ids["A"]["moments"]!=ids["O"]["moments"]
    for code in CODES+CODES[::-1]:
        status=transfer(r,opt,buf,ids,code);assert status["moments"]["n"]==18
        toy(1.)
    print("passed",m,len(rows["A"]),len(tests),design["probes"]["choices"],flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])


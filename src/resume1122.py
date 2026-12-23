"""Continue after a single pair, resetting AdamW or omitting only that step from its first moments."""
import os,time,sys,sqlite3,copy
from pathlib import Path
import adam1119 as cut
from adam1119 import c,ROOT,br,st,t,l,q,sha,hx,read,put,SEED,sense,color,geo,PROBE
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1122_pre.md"
ARMS=("AResume","OResume","AOmit","OOmit")
def context(m,s,a):
    assert a=="Resume" and s==SEED
    z,data,w,sig,texts,units,source=cut.context(m,s,"Adam")
    pins=sig["files"].copy()
    base=st.check(1119,m,s,"Adam",pins)
    pr=read(c.dest(1119,m,s,"Adam")/"checked.json")
    f=c.folder(1119,m,s,"Adam",pr["gpu"])
    x=f/"sealed.json";obj=read(x)
    assert pr["sealed"]==sha(x) and obj["sig"]==sig and obj["hashes"]==cut.assets(f)
    reference=read(f/"training.json")
    assert all(reference[code]["end"]==base["final"][code] for code in cut.ARMS)
    pins.update(c.pins([HERE,DOC,x]));pins.update(obj["hashes"])
    return z,data,w,dict(**{k:v for k,v in sig.items() if k not in ("files","arm","study")},
           study=1122,arm=a,files=pins),texts,units,source,reference,base

def modify(r,opt,prior,now,mode):
    import torch
    cut.t.restore(r,opt,(now[0],copy.deepcopy(now[1])))
    if mode=="Resume":
        opt=torch.optim.AdamW(r.params,lr=l.LR,weight_decay=.01,fused=r.params[0].device.type=="cuda")
        assert not opt.state
        status=dict(weights=color.initial(r),moments=dict(n=0))
    else:
        assert mode=="Omit"
        state=opt.state_dict()
        assert len(state["param_groups"])==1
        beta=state["param_groups"][0]["betas"][0];assert beta==.9
        for k,unit in state["state"].items():
            old=prior[1]["state"][k]
            assert old["step"].item()==17 and unit["step"].item()==18
            previous=old["exp_avg"]*beta
            unit["exp_avg"].copy_(previous)
            assert torch.equal(unit["exp_avg"],previous)
            assert torch.equal(unit["exp_avg_sq"],now[1]["state"][k]["exp_avg_sq"])
        status=cut.identity(r,opt)
    return opt,status

def audit(train,raw,design,rows,base,reference):
    assert base["design"]==design and set(train)==set(raw)==set(ARMS)
    for code,h in train.items():
        w=code[0];mode=code[1:]
        assert h["before"]==base["final"][w]
        assert h["cut"]["weights"]==h["before"]["weights"]
        state=h["cut"]["moments"]
        if mode=="Resume":
            assert state==dict(n=0) and h["end"]["moments"]["n"]==45
        else:
            now=h["before"]["moments"]
            for key in ("exp_avg_sq","groups","n"):assert now[key]==state[key]
            assert h["end"]["moments"]["n"]==63
        assert set(h["probes"])==set(map(str,PROBE))
        assert h["probes"]["18"]==reference[w]["probes"]["18"]
        l.checkbill(h["bill"],rows[w])
        control=reference[w+w]["bill"]
        for k in ("loss","grad"):assert h["bill"][k][:19]==control[k][:19]
        assert h["bill"]["padded"]==control["padded"]
        assert len(raw[code])==1600 and hx(raw[code])==h["outputs"]
    assert train["AOmit"]["cut"]["moments"]["exp_avg"]==train["OOmit"]["cut"]["moments"]["exp_avg"]
    return True
def execute(r,rows,tests,probes,design,base,reference):
    import torch
    tic=time.monotonic();train={};raw={}
    r.opt=None;r.net.train()
    opt=torch.optim.AdamW(r.params,lr=l.LR,weight_decay=.01,fused=True)
    prefix=[t.step(r,opt,rows["A"][j],j) for j in range(17)]
    prior=t.snapshot(r,opt)
    assert cut.identity(r,opt)==base["prefix"]
    for w in "AO":
        t.restore(r,opt,(prior[0],copy.deepcopy(prior[1])))
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            first=prefix+[t.step(r,opt,rows[w][17],17)]
            opt.zero_grad(set_to_none=True)
            before=cut.identity(r,opt)
            assert before==base["final"][w]
            now=t.snapshot(r,opt)
        for mode in ("Resume","Omit"):
            code=w+mode
            opt,status=modify(r,opt,prior,now,mode)
            assert status["weights"]==before["weights"] and all(x.grad is None for x in r.params)
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                stats=list(first);scores={"18":sense.measure(r,probes)}
                for j in range(18,63):
                    stats.append(t.step(r,opt,rows[w][j],j))
                    if j+1 in PROBE:scores[str(j+1)]=sense.measure(r,probes)
                opt.zero_grad(set_to_none=True)
                end=cut.identity(r,opt)
                raw[code]=cut.generate(r,tests)
                train[code]=dict(bill=cut.bill(rows[w],stats),probes=scores,before=before,
                     cut=status,end=end,outputs=hx(raw[code]))
                print(code,train[code]["outputs"],round(time.monotonic()-tic,2),flush=True)
        del now
    audit(train,raw,design,rows,base,reference)
    return train,raw
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];tic=time.monotonic()
    z,data,w,sig,texts,units,source,reference,base=context(m,s,a)
    assert not c.dest(1122,m,s,a).exists()
    out=c.folder(1122,m,s,a,job);out.mkdir(exist_ok=False)
    r=br.init(m,s,out,w)
    assert color.initial(r)==base["initial"]
    rows,tests,probes,design=cut.prepare(q.r.CachedSize(r.tok),z,data,texts,units,source)
    train,raw=execute(r,rows,tests,probes,design,base,reference)
    put(out/"training.json",train);put(out/"generations.json",raw)
    assert context(m,s,a)[3]==sig
    put(out/"sealed.json",dict(sig=sig,job=job,hashes=cut.assets(out),initial=base["initial"],design=design,
                   seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    z,data,w,sig,texts,units,source,reference,base=context(m,s,a)
    out=c.folder(1122,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["sig"]==sig and seal["hashes"]==cut.assets(out) and seal["job"]==job
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,tests,probes,design=cut.prepare(tk,z,data,texts,units,source)
    assert seal["initial"]==base["initial"] and seal["design"]==design
    raw=read(out/"generations.json");train=read(out/"training.json")
    audit(train,raw,design,rows,base,reference)
    panels={};done={};pref={}
    for code in ARMS:
        tab,render=geo.maps.collect(tk,*data,{"Dual":tests},{"Dual":raw[code]})
        panels[code]=tab["Dual"]
        for k,v in render.items():assert done.setdefault(k,v)==v
        pref[code]={j:t.measures(x,design) for j,x in train[code]["probes"].items()}
    geo.receipt.register(out,1122,job,m,s,a,
             dict(panels=panels,design=design,initial=seal["initial"],pref=pref,seconds=seal["seconds"]),done)

def pre(m):
    from types import SimpleNamespace
    import torch
    z,data,w,sig,texts,units,source,reference,base=context(m,SEED,"Resume")
    rows,tests,probes,design=cut.prepare(q.r.CachedSize(c.get_tokenizer(m)),z,data,texts,units,source)
    assert base["design"]==design
    r=SimpleNamespace(net=torch.nn.Linear(2,1));r.params=list(r.net.parameters())
    opt=torch.optim.AdamW(r.params,lr=l.LR,weight_decay=.01)
    def toy():
        opt.zero_grad(set_to_none=True)
        r.net(torch.tensor([[1.,.8]])).sum().backward()
        opt.step();opt.zero_grad(set_to_none=True)
    for _ in range(17):toy()
    prior=t.snapshot(r,opt);toy();before=cut.identity(r,opt);now=t.snapshot(r,opt)
    for mode in ("Resume","Omit"):
        opt,status=modify(r,opt,prior,now,mode)
        assert before["weights"]==status["weights"]
        if mode=="Omit":
            assert before["moments"]["exp_avg_sq"]==status["moments"]["exp_avg_sq"]
            assert before["moments"]["exp_avg"]!=status["moments"]["exp_avg"]
        toy();assert cut.identity(r,opt)["moments"]["n"]==(1 if mode=="Resume" else 19)
    print("passed",m,len(tests),design["probes"]["choices"])
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])


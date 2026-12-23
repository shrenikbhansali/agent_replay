"""All remaining eligible step contrasts for the verified dialogue log."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
import sys,time,sqlite3,copy
from pathlib import Path
import fixed1123 as fixed
from fixed1123 import single,h,c,st,cut,q,br,read,hx,put,sha,ROOT,l,S,color,t
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1132_pre.md"
SOURCE=ROOT/"results/program/1123/large3.json"
LOCK=ROOT/"results/program/1132/locked.json"
TRIO=("gr8","phi14","olmo13")
STEPS=(*range(5,12),*range(14,21))
LABELS=("Large","Small")
def design():
    obj=read(single.LOCK)["plan"]
    assert obj["selected"]["step"]==4 and len(obj["states"])==15
    plan={"J%02d"%j:dict(step=j,**obj["states"][str(j)]) for j in STEPS}
    assert len({r[a] for r in plan.values() for a in LABELS})==28
    assert all(obj["margin"][str(r["Large"])]>obj["margin"][str(r["Small"])] for r in plan.values())
    return plan
def lock():
    pins=c.pins([HERE,DOC,SOURCE,single.LOCK,fixed.HERE,fixed.DOC,single.HERE,single.DOC,single.SCORES,Path(st.__file__)])
    assert read(SOURCE)["students"]==list(TRIO)
    st.export(LOCK,dict(pins=pins,job=os.environ["SLURM_JOB_ID"],plan=design()))
def context(m,s):
    assert m in TRIO and s==S
    plan=design();ref=read(LOCK)
    assert plan==ref["plan"] and all(sha(ROOT/k)==v for k,v in ref["pins"].items())
    v,prior=fixed.context(m,s,"FixedAgree")
    pins={**prior["files"],**ref["pins"],**c.pins([LOCK])}
    body=st.check(1123,m,s,"FixedAgree",pins)
    pr=read(c.dest(1123,m,s,"FixedAgree")/"checked.json")
    path=c.folder(1123,m,s,"FixedAgree",pr["gpu"])
    z=read(path/"sealed.json")
    assert z["sig"]==prior and z["job"]==pr["gpu"] and sha(path/"sealed.json")==pr["sealed"]
    assert read(SOURCE)["checks"][m]["Agree"]["gpu"]==pr["gpu"]
    assert hx(z["training"])==body["training"] and single.assets(path)==z["hashes"]
    assert z["training"]["end"]["weights"]==body["trained"] and z["training"]["deterministic"]
    pins.update(z["hashes"]);pins.update(c.pins([path/"sealed.json"]))
    sig=dict(model=m,seed=s,files=pins,control=pr["gpu"],device=read(path/"environment.json")["device"])
    return v,body,z,read(path/"generations.json"),sig
def prepare(tk,v,prior,step):
    z,data,_,sig,texts,b,seal=v
    rows={};info={};common={}
    for a in LABELS:
        pick=dict(sig,arm=a,choice=step)
        alt,ref,tests,meta=single.prepare(tk,z,data,pick,texts,b)
        assert prior["training"]["steps"]["A"]==hx(ref)==seal["steps"]
        assert meta["step"]==step["step"] and meta["turn"]==step[a]
        assert meta["tests"]==prior["meta"]["tests"] and meta["version"]==prior["meta"]["version"]
        j=step["step"]-1
        assert ref[:j]==alt[:j] and ref[j]!=alt[j] and ref[j+1:]==alt[j+1:]
        assert common.setdefault("tests",hx(tests[0]))==hx(tests[0])
        src=data[0]["wave1"][step[a]]
        same=[int(x["service"]==src["service"]) for x in data[0]["dev_eval"]]
        assert all(x<=y for x,y in zip(meta["same"],same,strict=True))
        meta.update(service=src["service"],same_service=same,training=hx(alt))
        info[a]=meta;rows[a]=alt
    assert info["Large"]["training"]!=info["Small"]["training"] and len(tests[0]["X"])==730
    return rows,ref,tests,info
def evaluate(tk,v,body,control,answers,tests):
    # Supply the original C,D to the shared grader and retain only X for the new fit.
    assert len(answers)==730
    z=single.f.assess_dialogue(tk,dict(control,X=answers),v[1][0],tests[1])
    assert all(z[k]==v0 for k,v0 in body["grades"].items() if not k.endswith("X"))
    return {k:x for k,x in z.items() if k.endswith("X")}
def pre(m):
    v,body,prior,control,sig=context(m,S)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    for i,(tag,step) in enumerate(design().items()):
        rows,ref,tests,info=prepare(tk,v,prior,step)
        if i==0:
            result=evaluate(tk,v,body,control,control["X"],tests)
            assert result=={k:w for k,w in body["grades"].items() if k.endswith("X")}
        print(m,tag,[info[a]["turn"] for a in LABELS],flush=True)
    print("passed",m,sig["device"],flush=True)
def checkbill(rows,meta,prior,records):
    old=prior["training"];start=next(iter(meta.values()))["step"]-1
    assert start in [j-1 for j in STEPS] and set(records)==set(rows)==set(LABELS)
    for a,u in records.items():
        assert u["init"]==old["init"] and u["trained"]!=old["end"]["weights"]
        assert u["steps"]==meta[a]["training"]==hx(rows[a])
        assert u["deterministic"] and u["workspace"]==":4096:8"
        bill=u["bill"];l.checkbill(bill,rows[a])
        assert bill["padded"]==old["bill"]["padded"]
        for k in ("loss","grad"):assert bill[k][:start]==old["bill"][k][:start]
        assert u["end"]["moments"]["n"]==41 and u["trained"]==u["end"]["weights"]
        assert u["prefix"]["moments"]["n"]==start
    assert records["Large"]["prefix"]==records["Small"]["prefix"]
    assert records["Large"]["trained"]!=records["Small"]["trained"]
    return True
def execute(r,rows,ref,step,meta,prior,ids):
    import torch
    torch.use_deterministic_algorithms(True)
    j=step["step"]-1
    r.opt=None;r.net.train()
    opt=torch.optim.AdamW(r.params,lr=l.LR,weight_decay=.01,fused=True)
    init=color.initial(r);assert init==prior["initial"]
    first=[h.step(r,opt,ref[i],i) for i in range(j)];opt.zero_grad(set_to_none=True)
    start=t.snapshot(r,opt);prefix=cut.identity(r,opt)
    answers={};records={}
    for a in LABELS:
        tic=time.monotonic()
        torch.use_deterministic_algorithms(True);r.net.train()
        t.restore(r,opt,(start[0],copy.deepcopy(start[1])))
        assert cut.identity(r,opt)==prefix
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            stats=first+[h.step(r,opt,rows[a][i],i) for i in range(j,41)]
            opt.zero_grad(set_to_none=True);r.net.eval()
            end=cut.identity(r,opt)
            records[a]=dict(init=init,trained=end["weights"],steps=hx(rows[a]),bill=cut.bill(rows[a],stats),
                  prefix=prefix,end=end,deterministic=torch.are_deterministic_algorithms_enabled(),
                  workspace=os.environ["CUBLAS_WORKSPACE_CONFIG"])
            torch.use_deterministic_algorithms(False)
            answers[a]=l.generate(r,ids,cap=single.f.lang.CAP)
            assert len(answers[a])==730 and end==cut.identity(r,opt)
        print(step["step"],a,meta[a]["turn"],end["weights"],round(time.monotonic()-tic,1),flush=True)
    assert checkbill(rows,meta,prior,records)
    return answers,records
def run(m,s,a):
    import torch
    tic=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    v,body,prior,control,sig=context(m,s)
    step=design()[a];sig.update(arm=a,choice=step)
    assert not c.dest(1132,m,s,a).exists()
    out=c.folder(1132,m,s,a,job);out.mkdir(exist_ok=False)
    r=br.init(m,s,out,v[2])
    assert read(out/"environment.json")["device"]==sig["device"]
    rows,ref,tests,meta=prepare(q.r.CachedSize(r.tok),v,prior,step)
    answers,records=execute(r,rows,ref,step,meta,prior,tests[0]["X"])
    put(out/"generations.json",answers)
    assert dict(context(m,s)[-1],arm=a,choice=step)==sig
    put(out/"sealed.json",dict(job=job,sig=sig,hashes=single.assets(out),meta=meta,training=records,
           seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    v,body,prior,control,sig=context(m,s)
    step=design()[a];sig.update(arm=a,choice=step)
    out=c.folder(1132,m,s,a,job);z=read(out/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==single.assets(out)
    assert read(out/"environment.json")["device"]==sig["device"]
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ref,tests,meta=prepare(tk,v,prior,step)
    assert z["meta"]==meta and checkbill(rows,meta,prior,z["training"])
    raw=read(out/"generations.json");assert set(raw)==set(LABELS)
    grades={k:evaluate(tk,v,body,control,raw[k],tests) for k in LABELS}
    c.certify(out,c.dest(1132,m,s,a),dict(model=m,seed=s,arm=a,grades=grades,
             training=hx(z["training"]),details=meta,seconds=z["seconds"]),job)
if __name__=="__main__":{"lock":lock,"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

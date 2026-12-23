"""Use deterministic training for dialogue, including a new agreement control."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
import time,sys,sqlite3,copy
from pathlib import Path
import state1124 as h
from state1124 import single,cut,c,t,l,read,sha,put,S,br,q,color,hx,ROOT,st
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1123_check.md"
CODES={"Agree":"AA","Large":"LL","Small":"SS","AL":"AL","LA":"LA"}
def parse(a):
    assert a.startswith("Fixed") and a[5:] in CODES
    name=a[5:];code=CODES[name]
    return name,code,1124 if code in ("AL","LA") else 1123
def context(m,s,a):
    name,code,study=parse(a)
    v=single.context(m,s,"Small" if name=="Small" else "Large")
    sig=dict(**v[3],implementation="deterministic",case=a,run=study,code=code)
    sig["files"].update(c.pins([HERE,DOC,h.HERE,cut.HERE,t.HERE,t.DOC,t.b.HERE,t.b.DOC]))
    for learner in ("gr8","phi14"):
        check=st.check(1123,learner,S,"Prefix",sig["files"])
        assert check["same"]==dict(default=False,strict=True)
    return v,sig
def prepare(tk,v):
    rows,ref,tests,meta=single.prepare(tk,v[0],v[1],*v[3:-1])
    label="S" if v[3]["arm"]=="Small" else "L"
    assert meta["step"]==4 and len(rows)==41 and ref[:3]==rows[:3] and ref[4:]==rows[4:]
    assert hx(ref)==v[-1]["steps"]
    return {"A":ref,label:rows},tests,meta
def audit(batches,code,trace,initial,original):
    assert trace["deterministic"] is True and trace["workspace"]==":4096:8"
    assert trace["init"]==initial==original["initial"]
    pre=trace["prefix"];ids=trace["checkpoints"]
    assert pre["moments"]["n"]==3 and set(ids)==set(batches)==set(trace["early"])
    assert all(v["moments"]["n"]==4 for v in ids.values())
    assert len({v["moments"]["groups"] for v in ids.values()})==1
    w,o=code
    assert trace["mix"]==dict(weights=ids[w]["weights"],moments=ids[o]["moments"])
    assert trace["steps"]=={a:hx(v) for a,v in batches.items()}
    assert trace["end"]["moments"]["n"]==41
    assert trace["bill"]["padded"]==original["bill"]["padded"]
    l.checkbill(trace["bill"],batches[w])
    for key in ("loss","grad"):
        for arm,early in trace["early"].items():
            l.checkbill(early,batches[arm][:4])
            assert trace["bill"][key][:3]==early[key][:3]
        assert trace["bill"][key][:4]==trace["early"][w][key]
    return True
def execute(r,batches,code,initial,prior):
    import torch
    r.opt=None;r.net.train()
    opt=torch.optim.AdamW(r.params,lr=l.LR,weight_decay=.01,fused=True)
    trace=dict(init=color.initial(r),deterministic=torch.are_deterministic_algorithms_enabled(),
        workspace=os.environ["CUBLAS_WORKSPACE_CONFIG"],steps={k:hx(v) for k,v in batches.items()})
    first=[h.step(r,opt,batches["A"][j],j) for j in range(3)]
    opt.zero_grad(set_to_none=True)
    start=t.snapshot(r,opt);trace["prefix"]=cut.identity(r,opt)
    ids={};states={};records={};early={}
    for tag,steps in batches.items():
        t.restore(r,opt,(start[0],copy.deepcopy(start[1])))
        assert cut.identity(r,opt)==trace["prefix"]
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            records[tag]=first+[h.step(r,opt,steps[3],3)]
            opt.zero_grad(set_to_none=True)
            states[tag]=t.snapshot(r,opt);ids[tag]=cut.identity(r,opt)
            early[tag]=cut.bill(steps[:4],records[tag])
    del start
    mix=cut.transfer(r,opt,states,ids,code)
    del states
    print(code,"prefix",trace["prefix"]["weights"],"checkpoint",mix["weights"],flush=True)
    w=code[0];stats=list(records[w])
    for j in range(4,41):stats.append(h.step(r,opt,batches[w][j],j))
    opt.zero_grad(set_to_none=True);r.net.eval()
    trace.update(checkpoints=ids,mix=mix,early=early,bill=cut.bill(batches[w],stats),end=cut.identity(r,opt))
    assert audit(batches,code,trace,initial,prior)
    return trace
def run(m,s,a):
    import torch
    name,code,study=parse(a);tic=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    v,sig=context(m,s,a)
    assert not c.dest(study,m,s,a).exists()
    out=c.folder(study,m,s,a,job);out.mkdir(exist_ok=False)
    r=br.init(m,s,out,v[2]);initial=color.initial(r)
    assert initial==v[-1]["initial"]
    batches,tests,meta=prepare(q.r.CachedSize(r.tok),v)
    torch.use_deterministic_algorithms(True)
    start=time.monotonic();trace=execute(r,batches,code,initial,v[-1]);finish=time.monotonic()
    torch.use_deterministic_algorithms(False)
    raw=single.generate(r,tests[0])
    assert color.initial(r)==trace["end"]["weights"] and context(m,s,a)[1]==sig
    put(out/"generations.json",raw)
    put(out/"sealed.json",dict(job=job,sig=sig,hashes=single.assets(out),initial=initial,training=trace,
            meta=meta,train=finish-start,seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    name,code,study=parse(a)
    v,sig=context(m,s,a)
    out=c.folder(study,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["job"]==job and seal["sig"]==sig and seal["hashes"]==single.assets(out)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    batches,tests,meta=prepare(tk,v)
    trace=seal["training"]
    assert seal["meta"]==meta and audit(batches,code,trace,seal["initial"],v[-1])
    grades=single.f.assess_dialogue(tk,read(out/"generations.json"),v[1][0],tests[1])
    c.certify(out,c.dest(study,m,s,a),dict(model=m,seed=s,arm=a,grades=grades,training=hx(trace),
        checkpoints=trace["checkpoints"],trained=trace["end"]["weights"],details=meta,seconds=seal["seconds"]),job)
def pre(m):
    fixed={}
    for label in ("Large","Small"):
        v,sig=context(m,S,"Fixed"+label)
        tk=q.r.CachedSize(c.get_tokenizer(m))
        batches,tests,meta=prepare(tk,v)
        assert fixed.setdefault("base",hx(batches["A"]))==hx(batches["A"])
        assert fixed.setdefault("tests",hx(tests[0]))==hx(tests[0])
        path=c.folder(1106,m,S,"D_Min",sig["ancestor"])
        assert single.f.assess_dialogue(tk,read(path/"generations.json"),v[1][0],tests[1])==v[-2]["grades"]
        print(m,label,meta["step"],meta["turn"],sum(meta["same"]),flush=True)
    print("passed",m,flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

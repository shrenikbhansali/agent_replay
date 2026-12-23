"""Pre-score a single changed pair on a dialogue turn; keep the entire original batch constant."""
import os,sys,time,sqlite3,math
from pathlib import Path
import score1110 as score
from score1110 import t,c,sha,read,hx,put,q,l,rule,st,ROOT,br,color
from single1106 import f
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1123_pre.md"
FOLLOW=ROOT/"notes/1124_pre.md"
S="94301"
SCORES=c.P/"1110"/"all.json"
CONTROL=c.P/"1106"/"dseven.json"
LOCK=c.P/"1123"/"locked.json"
ARMS=("Large","Small")

def assignment(z):
    learners=z["models"]
    sc=read(SCORES)["values"]
    assert set(learners)==set(sc) and len(sc)==7
    ids=score.eligible(z);ix=rule.selected(z,S)
    assert len(ids)==114 and len(ix)==164
    for m in learners:
        assert sc[m]["info"]["D"]["ids"]==ids
        assert len(sc[m]["decisions"]["D"]["margin"])==114
    lookup={i:math.fsum(sc[m]["decisions"]["D"]["margin"][k] for m in learners)/7. for k,i in enumerate(ids)}
    steps={};best=None
    for j in range(4,21):
        flexible=[i for i in ix[4*j-4:4*j] if i in lookup]
        if len(flexible)<2:continue
        large=min(flexible,key=lambda i:(-lookup[i],i))
        small=min(flexible,key=lambda i:(lookup[i],i))
        gap=lookup[large]-lookup[small]
        steps[str(j)]=dict(Large=large,Small=small,spread=gap,all=flexible)
        if best is None or gap>best["spread"]:best=dict(step=j,Large=large,Small=small,spread=gap)
    assert best is not None and best["spread"]>0 and best["Small"]!=best["Large"]
    return dict(selected=best,states=steps,margin={str(i):lookup[i] for i in ids},order=hx(ix))
def lock(tag):
    z,data,w,sig,texts=t.setup("gr8",S,"D_Min")
    outcome=assignment(z)
    pins=c.pins([HERE,DOC,FOLLOW,SCORES,CONTROL,score.HERE,score.DOC,t.HERE,t.DOC,Path(st.__file__)])
    pins.update(sig["files"])
    for filename in (SCORES,CONTROL):
        for k,v in read(filename)["pins"].items():
            assert sha(ROOT/k)==v and pins.setdefault(k,v)==v
    selected=outcome["selected"]
    for a in ARMS:
        i=selected[a]
        assert all(z["masks"][t.SOURCE][i])
        calls=texts[t.SOURCE][4*i:4*i+4]
        assert calls==z["design"]["targets"][4*i:4*i+4]
        assert calls[0]==calls[1]!=calls[2]==calls[3]
    print(selected,flush=True)
    st.export(c.P/"1123"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=pins,plan=outcome))
def context(m,s,a):
    assert s==S and a in ARMS
    z,data,w,sig,texts=t.setup(m,s,"D_Min")
    outcome=assignment(z)
    assert read(LOCK)["plan"]==outcome
    ck=c.dest(1106,m,s,"D_Min")/"checked.json"
    pins=c.pins([HERE,DOC,FOLLOW,SCORES,CONTROL,score.HERE,LOCK,ck,Path(st.__file__)])
    base=st.check(1106,m,s,"D_Min",pins)
    pr=read(ck)
    out=c.folder(1106,m,s,"D_Min",pr["gpu"]);seal=read(out/"sealed.json")
    assert seal["job"]==pr["gpu"] and sha(out/"sealed.json")==pr["sealed"]
    assert seal["sig"]==sig and seal["hashes"]==f.assets(out)
    assert read(CONTROL)["checks"][m]["arms"]["Min"]["gpu"]==pr["gpu"]
    assert base["steps"]==seal["steps"] and base["details"]==seal["details"]
    assert base["initial"]==seal["initial"]==read(SCORES)["values"][m]["initial"]["D"]
    sig.update(arm=a,study=1123,choice=outcome["selected"],ancestor=pr["gpu"])
    sig["files"].update(pins);sig["files"].update(c.pins([out/"sealed.json"]));sig["files"].update(seal["hashes"])
    return z,data,w,sig,texts,base,seal

def prepare(tk,z,data,sig,texts,base):
    a=sig["arm"];sel=sig["choice"];i=sel[a];j=sel["step"]-1
    u,tests,meta=t.bank(tk,z,S,data)
    ref,info=t.direct(u,z,texts,S,"Min")
    assert hx(ref)==base["steps"] and {**info,**meta}==base["details"]
    plan=z["groups"][z["task"]]
    assignments=[int(v==i) for v in plan["kept"]]
    assert sum(assignments)==1 and t.assignment(z,t.SOURCE,assignments)==assignments
    literal,observed=t.check_text(z,texts[t.SOURCE],assignments)
    newplan={**plan,"preferred":assignments,"assignment":{**plan["assignment"],t.SOURCE:assignments}}
    altered={**z,"groups":{**z["groups"],z["task"]:newplan}}
    rows,summary=rule.prepare(u,altered,S,t.SOURCE)
    summary.update(literal=literal)
    for k in ("answers","hist","targets","literal","n","unique","physical","full_order"):
        assert summary[k]==info[k]
    assert summary["paired"] and summary["failed"]==0 and summary["conversion"]==1
    diffs=[(s,k) for s,group in enumerate(ref) for k,v in enumerate(group) if v!=rows[s][k]]
    pos=rule.selected(z,S).index(i)
    assert pos//4==j and diffs==[(j,4*(pos%4)+b) for b in range(4)]
    assert all(x[:3]==y[:3] for s0,t0 in zip(ref,rows,strict=True) for x,y in zip(s0,t0,strict=True))
    assert len(rows)==41 and base["cost"]==l.summarize(rows)
    selected=data[0]["wave1"][i]
    operation=selected["action"]
    assert selected["key"]==z["design"]["keys"][i]
    same=[int(r["action"]==operation) for r in data[0]["dev_eval"]]
    assert len(same)==730
    return rows,ref,tests,dict(**meta,**summary,observed=observed,step=j+1,turn=i,slot=pos%4,
            method=hx(operation),same=same)

def generate(r,ev):
    raw={}
    for k,ids in ev.items():
        raw[k]=l.generate(r,ids,cap=f.lang.CAP)
        print(k,len(raw[k]),flush=True)
    return raw
def assets(out):return c.pins([out/"environment.json",out/"generations.json"])
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];tic=time.monotonic()
    z,data,w,sig,texts,base,prior=context(m,s,a)
    assert not c.dest(1123,m,s,a).exists()
    out=c.folder(1123,m,s,a,job);out.mkdir(exist_ok=False)
    r=br.init(m,s,out,w);initial=color.initial(r)
    assert initial==base["initial"]
    rows,ref,tests,details=prepare(q.r.CachedSize(r.tok),z,data,sig,texts,base)
    begin=time.monotonic()
    bill=l.train(r,rows);trained=color.initial(r);finish=time.monotonic()
    assert trained!=initial
    for name in ("loss","grad"):
        n=details["step"]-1;assert bill[name][:n]==prior["bill"][name][:n]
    raw=generate(r,tests[0])
    put(out/"generations.json",raw)
    assert sig==context(m,s,a)[3]
    put(out/"sealed.json",dict(sig=sig,job=job,hashes=assets(out),initial=initial,trained=trained,bill=bill,
        steps=hx(rows),details=details,train=finish-begin,seconds=time.monotonic()-tic,
        peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    z,data,w,sig,texts,base,prior=context(m,s,a)
    out=c.folder(1123,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["job"]==job and seal["sig"]==sig and seal["hashes"]==assets(out)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ref,tests,meta=prepare(tk,z,data,sig,texts,base)
    assert meta==seal["details"] and hx(rows)==seal["steps"] and base["initial"]==seal["initial"]
    l.checkbill(seal["bill"],rows)
    for key in ("loss","grad"):
        n=meta["step"]-1;assert prior["bill"][key][:n]==seal["bill"][key][:n]
    assert seal["bill"]["padded"]==base["padded"]
    grades=f.assess_dialogue(tk,read(out/"generations.json"),data[0],tests[1])
    c.certify(out,c.dest(1123,m,s,a),dict(model=m,seed=s,arm=a,grades=grades,
              **{k:seal[k] for k in ("trained","initial","steps","details","seconds","train")}),job)
def pre(m):
    tk=q.r.CachedSize(c.get_tokenizer(m))
    for a in ARMS:
        z,data,w,sig,texts,base,prior=context(m,S,a)
        rows,ref,tests,meta=prepare(tk,z,data,sig,texts,base)
        calls=read(c.folder(1106,m,S,"D_Min",sig["ancestor"])/"generations.json")
        assert f.assess_dialogue(tk,calls,data[0],tests[1])==base["grades"]
        print(m,a,meta["step"],meta["turn"],sum(meta["same"]),meta["literal"],flush=True)
    print("passed",m,flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre,"lock":lock}[sys.argv[1]](*sys.argv[2:])


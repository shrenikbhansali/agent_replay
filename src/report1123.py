"""Within-optimizer-step tests of two dialogue approvals and full-state transplants."""
from pathlib import Path
import os,sys,sqlite3
import numpy as np
import state1124 as state
import turn1123 as f
import report1094 as old
from turn1123 import read,sha,hx,l,st,ROOT,c,q,S
from report1094 import p
HERE=Path(__file__).resolve()

def verify(study,m,a,pins,sig,tk,data,info):
    body=st.check(study,m,S,a,pins)
    assert (body["model"],body["seed"],body["arm"])==(m,S,a)
    proof=read(c.dest(study,m,S,a)/"checked.json")
    out=c.folder(study,m,S,a,proof["gpu"])
    seal=read(out/"sealed.json")
    assert proof["sealed"]==sha(out/"sealed.json")
    assert seal["job"]==proof["gpu"] and seal["sig"]==sig
    assert seal["hashes"]==(f.f.assets if study==1106 else f.assets)(out)
    pins.update(c.pins([out/"sealed.json"]));pins.update(seal["hashes"]);pins.update(sig["files"])
    assert f.f.assess_dialogue(tk,read(out/"generations.json"),data[0],info)==body["grades"]
    return body,seal,dict(gpu=proof["gpu"],cpu=proof["cpu"],seconds=seal["seconds"])

def load(m,names,pins):
    tk=q.r.CachedSize(c.get_tokenizer(m))
    record={};rows={};same={}
    for a in names:
        if a not in f.ARMS:continue
        z,data,w,sig,texts,base,prior=f.context(m,S,a)
        new,oldrows,tests,meta=f.prepare(tk,z,data,sig,texts,base)
        if "Agree" not in rows:
            checked,seal,record["Agree"]=verify(1106,m,"D_Min",pins,prior["sig"],tk,data,tests[1])
            assert checked==base and prior==seal and hx(oldrows)==seal["steps"]
            rows["Agree"]=old.observations("D",None,checked,None)
        body,seal,record[a]=verify(1123,m,a,pins,sig,tk,data,tests[1])
        assert body["initial"]==seal["initial"]==base["initial"]
        assert body["trained"]==seal["trained"]
        assert body["details"]==seal["details"]==meta
        assert body["steps"]==seal["steps"]==hx(new)
        l.checkbill(seal["bill"],new)
        assert seal["bill"]["padded"]==base["padded"]
        for k in ("loss","grad"):
            j=meta["step"]-1
            assert seal["bill"][k][:j]==prior["bill"][k][:j]
        rows[a]=old.observations("D",None,body,None)
        record[a].update(steps=seal["steps"],step=meta["step"],method=meta["method"],
                         slot=meta["slot"],turn=meta["turn"],n=sum(meta["same"]),literal=meta["literal"],
                         norm=seal["bill"]["grad"][j],control=prior["bill"]["grad"][j])
        same[a]=meta["same"]
    fixed={}
    for a in names:
        if a not in state.ARMS:continue
        ctx,sig,priors,target=state.context(m,S,a)
        batches,tests,meta=state.prepare(tk,ctx,priors)
        body,seal,record[a]=verify(1124,m,a,pins,sig,tk,ctx[1],tests[1])
        trace=seal["training"]
        state.compare(a,trace,priors,target,batches)
        assert trace["step"]==meta["step"]
        assert trace["checkpoints"]==body["checkpoints"]==fixed.setdefault("ids",trace["checkpoints"])
        assert body["training"]==hx(trace) and body["details"]==meta
        assert body["trained"]==trace["final"]["weights"]
        assert same["Large"]==meta["same"]
        rows[a]=old.observations("D",None,body,None)
    return rows,record,same
def diff(a,b):return {k:v-b[k] for k,v in a.items()}
def mean(a,b):return {k:(v+b[k])*.5 for k,v in a.items()}
def effects(y):
    for a,b in (("Large","Agree"),("Small","Agree"),("Large","Small"),("AL","Agree"),("Large","LA"),
                ("LA","Agree"),("Large","AL")):
        if a in y and b in y:y[a+"-"+b]=diff(y[a],y[b])
    if "AL" in y and "LA" in y:
        y["weights"]=mean(y["LA-Agree"],y["Large-AL"])
        y["state"]=mean(y["AL-Agree"],y["Large-LA"])
        y["interaction"]=diff(y["Large-LA"],y["AL-Agree"])
        for k,v in y["weights"].items():assert np.allclose(v+y["state"][k],y["Large-Agree"][k])
    return y
def main(tag,mm,names="Large,Small"):
    models=mm.split(",");arms=names.split(",")
    assert len(models)==len(set(models)) and arms in [["Large"],["Large","Small"],["Large","AL","LA"],["Large","Small","AL","LA"]]
    pins=c.pins([HERE,old.HERE,state.HERE,f.HERE,f.DOC,f.FOLLOW,f.LOCK,Path(p.__file__),Path(st.__file__)])
    groups,_=old.source("D")
    checks={};tabs={};by={}
    for m in models:
        x,checks[m],mask=load(m,arms,pins)
        for a,rows in mask.items():assert by.setdefault(a,rows)==rows
        for a,v in effects(x).items():tabs.setdefault(a,[]).append(v)
        print(m,[(a,round(float(x[a]["primary"].mean()*100),2)) for a in x],flush=True)
    shared={k:p.combine(u) for k,u in tabs.items()}
    def panel(mask,names):
        assert mask.shape==(730,) and mask.dtype==bool and mask.any()
        return {a:p.batch(groups,mask,shared[a],seed=11232026) for a in names}
    report=panel(np.ones(730,bool),list(shared))
    sub={}
    for arm,bits in by.items():
        m=np.asarray(bits,bool)
        names=["Agree",arm,arm+"-Agree"] if arm=="Small" else [k for k in shared if "Small" not in k]
        sub[arm]=dict(same=panel(m,names),different=panel(~m,names),n=int(m.sum()))
    study=1124 if "AL" in arms else 1123
    st.export(c.P/str(study)/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=pins,students=models,
          arms=arms,checks=checks,report=report,subgroups=sub,choice=read(f.LOCK)["plan"]["selected"]))
def test():
    rows={a:dict(y=np.array([x,x*x],float)) for a,x in zip(["Agree","Large","AL","LA","Small"],[1,4,2,3,1],strict=True)}
    effects(rows)
    assert np.allclose(rows["state"]["y"],[1,5])
    assert np.allclose(rows["weights"]["y"],[2,10])
    assert np.allclose(rows["interaction"]["y"],[0,4])
    print("passed")
if __name__=="__main__":{"main":main,"test":test}[sys.argv[1]](*sys.argv[2:])


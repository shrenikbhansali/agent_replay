"""Within-optimizer-step tests of two dialogue approvals and full-state transplants."""
from pathlib import Path
import os,sys,sqlite3
import numpy as np
import fixed1123 as fix
import state1124 as state
from report1123 import effects,diff,verify
import report1123 as oldreport
import turn1123 as f
import report1094 as old
from turn1123 import read,sha,hx,l,st,ROOT,c,q,S
from report1094 import p
HERE=Path(__file__).resolve()


def load(m,names,pins):
    rows={};record={};same={};constant={}
    for label in ["Agree",*names]:
        a="Fixed"+label
        _,code,study=fix.parse(a)
        v,sig=fix.context(m,S,a)
        tk=q.r.CachedSize(c.get_tokenizer(m))
        batches,tests,meta=fix.prepare(tk,v)
        if not rows:
            prev,prior,record["Original"]=verify(1106,m,"D_Min",pins,v[-1]["sig"],tk,v[1],tests[1])
            assert prev==v[-2] and prior==v[-1]
            rows["Original"]=old.observations("D",None,prev,None)
        body,seal,record[label]=verify(study,m,a,pins,sig,tk,v[1],tests[1])
        trace=seal["training"]
        assert fix.audit(batches,code,trace,seal["initial"],v[-1])
        assert seal["meta"]==meta==body["details"] and hx(trace)==body["training"]
        assert body["trained"]==trace["end"]["weights"] and body["checkpoints"]==trace["checkpoints"]
        def common(k,val):
            assert constant.setdefault(k,val)==val
        common("eval",hx(tests[0]));common("prefix",trace["prefix"])
        for b,x in trace["checkpoints"].items():
            common("state"+b,x);common("steps"+b,trace["steps"][b]);common("early"+b,trace["early"][b])
        for k in ("loss","grad"):common(k+code[0],trace["bill"][k][:5])
        rows[label]=old.observations("D",None,body,None)
        if label in ("Large","Small"):same[label]=meta["same"]
        record[label].update(steps=trace["steps"],step=meta["step"],method=meta["method"],slot=meta["slot"],
                   turn=meta["turn"],n=sum(meta["same"]),literal=meta["literal"],final=trace["end"],
                   norm=trace["bill"]["grad"][3],control=trace["early"]["A"]["grad"][3])
    rows["Agree-Original"]=diff(rows["Agree"],rows["Original"])
    record["common"]=constant
    return rows,record,same
def main(tag,mm,names="Large,Small"):
    models=mm.split(",");arms=names.split(",")
    assert len(models)==len(set(models)) and arms in [["Large"],["Large","Small"],["Large","AL","LA"],["Large","Small","AL","LA"]]
    pins=c.pins([HERE,fix.HERE,fix.DOC,oldreport.HERE,old.HERE,state.HERE,f.HERE,f.DOC,f.FOLLOW,f.LOCK,Path(p.__file__),Path(st.__file__)])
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



"""Test cross-role redaction training with every conventional handoff unchanged."""
from pathlib import Path
import sqlite3,sys,os,itertools
import report1079 as prev
import paired1090 as task
from report1079 import b,c,p,d,read,sha,hx,st
HERE=Path(__file__).resolve()
def audit(m,s,rule,arms,src):
    baseline,log,h,raw=prev.artifacts(1067,m,s,"Strong_"+rule,src)
    result=dict(Prior=baseline)
    checks={};same={}
    for a in arms:
        name=rule+"_"+a
        z,r,after,new=prev.artifacts(1090,m,s,name,src)
        assert r["sig"]==task.context(m,s,name)[-1]
        info=z["details"];bill=z["cost"]
        assert info["base"]==baseline["details"] and info["reference"]==log["steps"]
        assert info["method"]==a and info["bill"]==baseline["cost"]
        base=info["bill"];n=sum(int(x>0) for x in task.RULES[a])
        assert base["n"]*4==bill["n"] and n*base["nonzero"]==bill["nonzero"]==info["positive"]
        assert base["steps"]==bill["steps"] and abs(base["mass"]-bill["mass"])<1e-8
        for tag in ("physical","groups","responses","variants","reference","bill","base"):
            assert same.setdefault(tag,info[tag])==info[tag]
        if a in ("Paired","Apart","Independent"):
            for tag in ("margins","tokens"):assert same.setdefault(tag,info[tag])==info[tag]
        for tag in ("positive","distinct"):assert same.setdefault(tag,info[tag]//n)*n==info[tag]
        for tag in ("n","steps","inp","out"):assert same.setdefault(tag,bill[tag])==bill[tag]
        assert same.setdefault("padded",z["padded"])==z["padded"]
        assert same.setdefault("start",r["sig"]["initial"])==r["sig"]["initial"]
        checks[a]=dict(adapter=after,steps=r["steps"],original_adapter=after==h,original_outputs=raw==new,
                   details=info,cost=bill,train=z["train"],seconds=z["seconds"])
        result[a]=z
    return result,dict(common=same,original=h,original_cost=baseline["cost"],original_padded=baseline["padded"],checks=checks)
def main(tag,mm,ss,rule,aa):
    agents,seeds,arms=[t.split(",") for t in (mm,ss,aa)]
    assert all(v and len(set(v))==len(v) for v in (agents,seeds,arms))
    assert set(arms)<=set(task.RULES)
    groups,ref=d.checked()
    src={**b.pins(),**c.pins([HERE,prev.HERE,task.HERE,task.DOC,task.order.HERE,task.order.DOC,task.old.HERE,
                               task.old.DOC,task.bare.HERE,task.bare.DOC])}
    fits=[];bins={};checks={}
    pairs=[(a,"Prior") for a in arms]+[(a,"Intact") for a in arms if "Intact" in arms and a!="Intact"]
    extra=[("Apart","Paired"),("Independent","Paired"),("Independent","Apart"),("Apart","Bare"),("Paired","Bare")]
    pairs.extend((a,b0) for a,b0 in extra if a in arms and b0 in arms)
    for m,s in itertools.product(agents,seeds):
        key=m+"_"+s;fits.append([m,s])
        tables,checks[key]=audit(m,s,rule,arms,src)
        b.evaluate(tables,bins,pairs)
        print(key,[(a,t["cost"]["nonzero"]) for a,t in tables.items()],flush=True)
    report=b.summaries(groups,bins)
    st.export(st.RESULTS/"1090"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,
           fits=fits,checks=checks,rule=rule,arms=arms,report=report))
if __name__=="__main__":main(*sys.argv[1:])

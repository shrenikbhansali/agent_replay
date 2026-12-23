"""Disaggregate a verified singleton intervention by the service that received it."""
from pathlib import Path
import sys,os,sqlite3,collections
import numpy as np
import reportfixed1123 as f
from reportfixed1123 import c,read,st,sha,hx,ROOT,p,S
import report1132 as rel
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1133_pre.md"
KEYS=("primary","other_goldX","X","legal_error","validX","alignedX","C","D","all_XCD")
def design(v):
    z=v[0];b=v[1][0];ids=f.f.rule.selected(z,S)
    plan=read(f.f.LOCK)["plan"]["selected"]
    records=[b["wave1"][i] for i in ids]
    test=b["dev_eval"]
    assert len(records)==164 and len(test)==730
    def freq(items,key):return dict(collections.Counter(t[key] for t in items))
    training=freq(records,"service")
    services=sorted(set(t["service"] for t in test))
    assert len(services)==10 and set(training)<=set(services)
    chosen={}
    for name in ("Large","Small"):
        i=plan[name];x=b["wave1"][i]
        assert i in ids and all(z["masks"][f.f.t.SOURCE][i])
        chosen[name]=dict(id=i,service=x["service"],operation=hx(x["action"]),
              train_operation=freq(records,"action")[x["action"]],test_operation=freq(test,"action").get(x["action"],0))
    labels=[t["service"] for t in test]
    diag=[t["dialogue"] for t in test]
    clusters={k:len({g for s,g in zip(labels,diag) if s==k}) for k in services}
    assert set(clusters.values())=={32} and len(set(diag))==320
    info=dict(services=services,training=training,exposures={k:2*training.get(k,0) for k in services},
              test=freq(test,"service"),clusters=clusters,chosen=chosen)
    return info,labels,diag
def main(tag,mm,arms):
    students=mm.split(",");names=arms.split(",")
    assert names in [["Large"],["Large","Small"],["Large","Small","AL","LA"]]
    assert len(students)==len(set(students))
    pins=c.pins([HERE,DOC,f.HERE,f.fix.HERE,f.oldreport.HERE,f.f.LOCK,f.f.DOC,f.old.HERE,Path(st.__file__),Path(p.__file__)])
    checks={};tables={};fixed={}
    for m in students:
        v,_=f.fix.context(m,S,"FixedAgree")
        info,labels,groups=design(v)
        assert fixed.setdefault("data",hx([info,labels,groups]))==hx([info,labels,groups])
        rows,record,masks=f.load(m,names,pins);checks[m]=record
        for key,q in f.effects(rows).items():
            tables.setdefault(key,[]).append({n:q[n] for n in KEYS})
        print("checked",m,info["training"],flush=True)
    values={k:p.combine(rows) for k,rows in tables.items()}
    report={};summary={}
    for service in info["services"]:
        keep=np.array(labels)==service
        report[service]={a:{k:dict(mean=st.rounded(x[:,keep].mean()*100),
                  by_fit=st.rounded(x[:,keep].mean(1)*100)) for k,x in d.items()} for a,d in values.items()}
    for name in ("Large","Small"):
        if name not in names:continue
        omit=info["chosen"][name]["service"];keys=[s for s in info["services"] if s!=omit]
        mask=np.array(labels)!=omit
        data={}
        for a,d in values.items():
            if name=="Small" and a not in ("Agree","Small","Small-Agree"):continue
            if name=="Large" and "Small" in a:continue
            levels=p.batch(groups,mask,d,seed=11332026)
            delta={k:np.array([report[s][a][k]["mean"] for s in keys]) for k in KEYS}
            data[a]=dict(pooled=levels,equal={k:st.rounded(x.mean()) for k,x in delta.items()},
               lower=int((delta["primary"]<0).sum()),at_least_five=int((delta["primary"]<=-5).sum()))
        summary[name]=data
    st.export(c.P/"1133"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=pins,students=students,
              checks=checks,design=info,report=report,others=summary))
if __name__=="__main__":main(*sys.argv[1:])

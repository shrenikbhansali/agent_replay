"""Open new permutation outcomes only after cross-verifying all four locks."""
import sys,sqlite3,os,itertools
from pathlib import Path
import numpy as np
import report1066 as b
from report1066 import c,d,p,hx
import lock1087 as lock
from lock1087 import t,read,sha,st,ROOT
HERE=Path(__file__).resolve()
def open_lock(src):
    expected=lock.make()
    record=read(lock.OUT)
    assert record==dict(**expected,job=record["job"])
    src.update(record["pins"]);src.update(c.pins([lock.OUT]))
    return record["probes"]
def compare(ranks,tgt):
    n=0;agree=0
    for i,j in itertools.combinations(range(len(tgt)),2):
        y=np.sign(tgt[i]-tgt[j])
        if y==0:continue
        n+=1;z=np.sign(ranks[i]-ranks[j])
        agree+=1 if y==z else .5 if z==0 else 0
    return dict(pairs=n,correct=float(agree),fraction=float(agree/n) if n else None)
def matrix(entry,names):
    z=entry["scores"]
    views={}
    for t0 in t.METHODS:
        for field in ("logscore","positive","margin"):
            for token in ("sequence","first"):
                label=t0 if field=="logscore" and token=="sequence" else "_".join([t0,field,token])
                vals=[(z[n][t0] if token=="sequence" else z[n][t0]["first"])[field] for n in names]
                assert all(np.isfinite(vals))
                views[label]=vals
    return views
def observed(m,s,rule,names,entries,src):
    mats={}
    for k,name in enumerate(names):
        a=rule+"_"+name
        path,start,batches,files=t.weights(m,s,rule,name)
        assert {start}=={u["initial"] for u in entries} and {batches}=={u["batches"] for u in entries}
        key=str(path.relative_to(ROOT))
        assert [u["paths"][key] for u in entries if key in u["paths"]]==[sha(path)]
        src.update(files)
        z=b.load(1079,m,s,a,src)
        assert z["details"]["batches"]==batches
        y=b.combine(z["panels"]);g=y["Dual"];v=y["Alias"]
        stats=dict(AB=g["pixel_all"],C=v["pixel_all"],all16=g["pixel_all16"],AC=v["pixel_allM"],BC=v["pixel_allX"],
                   wrongAC=v["other_pixel_M"],wrongBC=v["other_pixel_X"],rejectAC=v["parse_fail_M"],rejectBC=v["parse_fail_X"])
        for key,ar in stats.items():
            assert ar.shape==(200,)
            mats.setdefault(key,[]).append(ar)
    return {k:np.stack(vals) for k,vals in mats.items()}
def analyze(names,entries,y):
    assert set(names)=={k for u in entries for k in u["scores"]}
    assert len({u["design"] for u in entries})==1
    x=matrix(dict(scores={k:v for u in entries for k,v in u["scores"].items()}),names)
    gap=y["C"].sum(1)
    choices={k:int(np.argmax(a)) for k,a in x.items()}
    if len(entries)==1:
        for a in t.METHODS:assert names[choices[a]]==entries[0]["ranks"][a][0]
    choices.update(OracleC=int(np.argmax(gap)),OracleAB=int(np.argmax(y["AB"].sum(1))))
    stored=dict(names=names,forecasts=x,choices={k:names[i] for k,i in choices.items()},
        measures={k:st.rounded(v.mean(1)*100) for k,v in y.items()},
        concordance={k:compare(a,gap) for k,a in x.items()},range=float(np.ptp(gap)/2),
        pair_difference=float(np.mean([abs(gap[i]-gap[j])/2 for i,j in itertools.combinations(range(len(names)),2)])))
    stats={}
    for k,a in y.items():
        selected={key:a[v] for key,v in choices.items()}
        selected.update(Uniform=a.mean(0))
        for key,values in selected.items():stats[k+"_"+key]=values
        for left,right in (("Primary","Uniform"),("Primary","Full"),("OracleC","Primary"),("Full","Uniform"),("Primary","OracleAB")):
            stats[k+"_"+left+"-"+right]=selected[left]-selected[right]
    return stored,stats
def reference(scores,labels):
    choices=[range(len(t["names"])) for t in scores.values()]
    outcomes=np.array([np.mean([v["measures"]["C"][i] for v,i in zip(scores.values(),ix,strict=True)]) for ix in itertools.product(*choices)])
    assert len(outcomes)==6**4
    elected=float(np.mean([v["measures"]["C"][v["names"].index(v["choices"]["Primary"])] for v in scores.values()]))
    return dict(n=len(outcomes),mean=float(outcomes.mean()),chosen=elected,as_good=int((outcomes>=elected-1e-9).sum()),
        quantiles=st.rounded(np.quantile(outcomes,[0,.025,.5,.975,1])),fraction=float((outcomes>=elected-1e-9).mean()))
def main(tag,which="primary"):
    src={**b.pins(),**c.pins([HERE,lock.HERE,t.HERE,t.DOC,t.order.HERE,t.order.DOC])}
    if which=="primary":
        probes=open_lock(src)
        scenarios=[(m,s,"I",t.SAMPLES,[probes[m+"_"+s]]) for m,s in lock.STRATA]
    elif which=="past":
        scenarios=[]
        for m,s in [*lock.STRATA,("ms24","106601"),("ms24","106602")]:
            rule="T" if m=="ms24" else "I"
            groups=["Prior","Mix"] if m=="ms24" else ["Prior"]
            entries=[lock.frame(m,s,rule+"_"+g,src) for g in groups]
            names=[a for g in groups for a in t.split(rule+"_"+g)[1]]
            scenarios.append((m,s,rule,names,entries))
    else:raise ValueError(which)
    bins=[];details={};labels=[]
    for m,s,rule,names,entries in scenarios:
        label=m+"_"+s
        y=observed(m,s,rule,names,entries,src)
        record,data=analyze(names,entries,y)
        details[label]=record;bins.append(data);labels.append(label)
        print(label,"C",record["measures"]["C"],"choices",record["choices"]["Primary"],record["choices"]["Full"],flush=True)
    groups,ref=d.checked()
    keys=[x["key"] for x in groups["Dual"]]
    stats=p.batch(keys,np.ones(200,bool),p.combine(bins),seed=10872026)
    select=reference(details,labels) if which=="primary" else None
    if which=="primary":
        assert abs(select["chosen"]-stats["levels"]["C_Primary"]["mean"])<1e-4
        assert abs(select["mean"]-stats["levels"]["C_Uniform"]["mean"])<1e-4
    st.export(st.RESULTS/"1087"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,labels=labels,
              kind=which,performance=stats,details=details,reference=select))
if __name__=="__main__":main(*sys.argv[1:])

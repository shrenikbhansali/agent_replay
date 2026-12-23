"""Averages conditional on four training databases. Every dialogue remains intact."""
import os,sys
from pathlib import Path
import numpy as np
import chat977 as chat
import cxpanel as panel
from chat977 import st
VIEWS=[*chat.VIEWS,"Rmap","Nmap","Rretry","Nretry"]
GRADES=["exact","silent","invalid","historical","detected","wrong","executed","stale"]
def measures(z):
    raw=z["rows"];assert len(raw)==367
    values={}
    for v in VIEWS:
        for k in GRADES:
            a=np.asarray([r["grades"][v][k] for r in raw],float)
            assert np.isin(a,[0,1]).all()
            values[v+"/"+k]=a
        for x,y,z in [("exact","invalid","wrong")]:
            assert (values[v+"/"+x]+values[v+"/"+y]+values[v+"/"+z]==1).all()
    for x,y in [("RE","R0"),("NE","N0"),("RE","NE"),("RE","RC"),("NE","NC"),("RE","RK"),("NE","NK"),
                ("RK","RC"),("NK","NC"),("RC","R0"),("NC","N0"),("H2","H0"),("Rmap","RE"),
                ("Nmap","NE"),("RE","H2"),("NE","H2"),("Rretry","RE"),("Nretry","NE")]:
        for k in GRADES:values[x+"-"+y+"/"+k]=values[x+"/"+k]-values[y+"/"+k]
    return values

def report(meta,results):
    vals=panel.combine(results)
    def mask(k):return np.asarray([bool(t[k]) for t in meta])
    group=[x["group"] for x in meta]
    db=[x["db"] for x in meta]
    assert len(set(group))==178 and len(set(db))==4
    changed=mask("changed");good=mask("prior_ok")
    scorable=mask("scorable")
    cuts=dict(all=np.ones(len(meta),bool),changed=changed,good=changed&good,bad=changed&~good,
          eligible=mask("memory"),rescored=scorable,good_scored=changed&good&scorable,
          first_follow=np.asarray([x["turn"]==1 for x in meta]))
    assert np.sum(changed)==189 and np.sum(changed&good)==90 and np.sum(scorable)==362
    slim={k:v for k,v in vals.items() if k.split("/")[1] in ("exact","silent","invalid")}
    out={k:panel.batch(group,z,vals if k=="all" else slim,seed=9772026) for k,z in cuts.items()}
    out["database"]=panel.bygroup(db,slim)
    out["corpus"]=panel.bygroup([x["corpus"] for x in meta],slim)
    return out

def main(tag,ms,ss="97101",aa="Cold,Stable,Vary"):
    models,seeds,arms=(q.split(",") for q in (ms,ss,aa))
    assert all(len(z)==len(set(z)) for z in (models,seeds,arms))
    pins={str(p.relative_to(st.ROOT)):st.sha(p) for p in (Path(__file__),Path(st.__file__),Path(panel.__file__),chat.MANIFEST)}
    calc={};fits=[];meta=None;ids={}
    for m in models:
        for s in seeds:
            fits.append((m,s));r={}
            for a in arms:
                z=st.check(977,m,"97101" if a=="Cold" else s,a,pins)
                x=[{k:v for k,v in row.items() if k!="grades"} for row in z["rows"]]
                assert ids.setdefault(m,z["ids"])==z["ids"]
                if meta is None:meta=x
                assert x==meta
                r[a]=measures(z);calc.setdefault(a,[]).append(r[a])
            for a,b in [("Stable","Cold"),("Vary","Cold"),("Vary","Stable")]:
                if not {a,b}<=set(arms):continue
                calc.setdefault(a+"-"+b,[]).append({k:v-r[b][k] for k,v in r[a].items()})
    results={}
    keys=["R0/exact","RE/exact","RC/exact","RK/exact","RE-R0/silent","RE-NE/silent","H2/exact","Rmap/exact"]
    for a,x in calc.items():
        z=results[a]=report(meta,x)
        for q in ("all","changed","good"):
            print(a,q,{k:round(z[q]["levels"][k]["mean"],2) for k in keys},flush=True)
    st.export(st.RESULTS/"977"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=pins,fits=fits,report=results))
if __name__=="__main__":main(*sys.argv[1:])

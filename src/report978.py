"""All retail outcomes grouped by the customer who owns the order."""
import os,sys
from pathlib import Path
import numpy as np
from report953 import CRITERIA,r,metric,st,p
from report974 import contrasts

def vals(items):
    result={}
    for v,info in items.items():
        for k in (*CRITERIA,"lenient","stopped"):
            y=np.array([z[k] for z in info["grades"]],float)
            assert y.shape==(916,) and np.isin(y,[0,1]).all() and y.sum()==info["metrics"]["all"]["totals"][k]
            result[v+"/"+k]=y
        assert np.all(result[v+"/wrong"]+result[v+"/success"]<=1)
    for k in (*CRITERIA,"lenient","stopped"):result["C-F/"+k]=result["C/"+k]-result["F/"+k]
    return result

def main(tag,ms,ss="94301",aa="Cold,B,Auto_Conflict,Auto_Agreement"):
    models,seeds,arms=[q.split(",") for q in [ms,ss,aa]]
    assert all(len(set(q))==len(q) and q for q in (models,seeds,arms))
    src=metric.pins()
    src.update({str(t.relative_to(st.ROOT)):st.sha(t) for t in
       [Path(__file__),Path(st.__file__),Path(p.__file__),st.ROOT/"src/report974.py",st.ROOT/"src/report953.py"]})
    users={x["key"]:x["customer"] for x in r.usable("evaluation")}
    assert len(users)==229 and len(set(users.values()))==84
    meta=None;bins={};fits=[]
    pairs=contrasts(arms)
    for a,b in [("B","Cold"),("U_Human","U_Fresh"),("Cross","Match"),("Cross","Solo"),("Once","OnceMatch")]:
        if a in arms and b in arms and (a,b) not in pairs:pairs.append((a,b))
    for m in models:
        ids=None
        for s in seeds:
            y={};fits.append((m,s))
            for a in arms:
                if a=="Cold":
                    q={k:st.check(953,m,"95301",k,src) for k in "FC"}
                    assert q["F"]["info"]==q["C"]["info"]
                    panel=q["F"]["info"]
                else:
                    z=st.check(978,m,s,a,src)
                    q=z["views"];panel=z["info"]
                    if ids is None:ids=z["ids"]
                    assert z["ids"]==ids
                if meta is None:meta=panel
                assert panel==meta
                y[a]=vals(q);bins.setdefault(a,[]).append(y[a])
            for a,b in pairs:
                bins.setdefault(a+"-"+b,[]).append({k:v-y[b][k] for k,v in y[a].items()})
    cells={(x["version"],x["key"]) for x in meta}
    assert cells=={(v,k) for v in ["nest","merged","deprec","behavior"] for k in users}
    labels=[x["version"] for x in meta]
    orders=[x["op"] for x in meta]
    clusters=[users[x["key"]] for x in meta]
    result={}
    for k,rows in bins.items():
        q=p.combine(rows)
        out=result[k]=dict(all=p.batch(clusters,np.ones(916,bool),q,seed=9782026),
                            operations=p.bygroup(orders,q),versions=p.bygroup(labels,q))
        for v in sorted(set(labels)):
            out[v]=p.batch(clusters,np.array(labels)==v,q,seed=9782026)
        print(k,{t:round(out["all"]["levels"][t]["mean"],2) for t in
             ("F/success","C/success","F/exact","C/exact","F/wrong","C/wrong")},flush=True)
    st.export(st.RESULTS/"978"/(tag+".json"),dict(pins=src,fits=fits,arms=arms,job=os.environ["SLURM_JOB_ID"],report=result))
if __name__=="__main__":main(*sys.argv[1:])

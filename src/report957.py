"""Compare current- and previous-interface calls after the 957 practice interventions."""
from pathlib import Path
import os,sys
import numpy as np
import cxpanel as p
import cxstats as st
import dialog942 as data

MAIN=["D","L","currentF","currentE","currentC","currentW","alignedF","alignedE",
      "bindingF","bindingE","legalF","legalE","obsoleteF","obsoleteE","methodF","methodE"]
def columns(old,new):
    y=np.asarray(old["grades"]["strict"],float)
    out=p.viewstats(y)
    assert new["views"]=="FECW"
    for k,v in {"current":"exact","aligned":"aligned_exact","legal":"well_formed_schema",
             "oldmethod":"old_method","method":"method","obsolete":"old_exact","keys":"keys",
             "values":"value_bag","alignkeys":"aligned_keys","oldkeys":"legacy_keys"}.items():
        for q,col in zip(new["views"],np.asarray(new["grades"][v],float).T,strict=True):
            out[k+q]=col
    for v in new["views"]:
        out["binding"+v]=out["aligned"+v]-out["current"+v]
        assert (out["binding"+v]>=0).all()
    allowed={"average":[0,.25,.5,.75,1],"withdrawal":[-1,0,1],"interaction":[-1,-.5,0,.5,1]}
    assert all(y.shape==(730,) and np.isin(y,allowed.get(k,[0,1])).all() for k,y in out.items())
    return out

def main(tag,ms,ss,rule,fs):
    models=ms.split(",");seeds=ss.split(",");families=fs.split(",")
    assert all(len(set(x))==len(x) for x in (models,seeds,families))
    xs=data.verified()["dev_eval"]
    pins={str(f.relative_to(st.ROOT)):st.sha(f) for f in (Path(__file__),Path(p.__file__),Path(st.__file__),data.OUT/"checked.json")}
    sig=None
    armnames=["B",rule,*families]
    pairs=[(rule,"B")]+[(fam,rule) for fam in families]
    for a,b in [("Human","Fresh"),("Tag","Consistent"),("Tag","Fixed"),("Tag","Human"),
                ("Tag","Method"),("Tag","Field"),("Field","Method")]:
        if a in families and b in families:pairs.append((a,b))
    fit=[];cost={};buckets={};info0=None
    for m in models:
        for s in seeds:
            fit.append((m,s))
            z={};collection=None;credit=None
            for a in armnames:
                nm=m+"_"+s+"_"+a
                if a=="B":
                    y=st.check(943,m,s,"B",pins)["dev_eval"]
                    current=st.check(945,m,s,"B",pins)
                elif a==rule:
                    y=st.check(944,m,s,rule,pins)
                    current=st.check(945,m,s,rule,pins)
                    collection=y["info"]["collect"]
                    stats=y["cost"]
                    cost[nm]=stats
                else:
                    r=st.check(957,m,s,rule+"_"+a,pins)
                    y=r["legacy"];current=r["current"]
                    assert r["details"]["collect"]==collection
                    assert r["details"]["eval_hash"]["legacy"]==basehash
                    changes=r["details"]["changes"]
                    if credit is None:credit=changes["credit"]
                    assert changes["credit"]==credit
                    for key,val in moves.items():assert changes[key]==val
                    for key in ("n","steps","mass","nonzero"):assert r["cost"][key]==stats[key]
                    cost[nm]={**r["cost"],"padded":r["padded"],"seconds":r["seconds"]}
                if a==rule:basehash=y["info"]["eval_hash"];moves=y["info"]["changes"]
                if info0 is not None:assert info0==current["info"]
                else:info0=current["info"]
                z[a]=columns(y,current)
                buckets.setdefault(a,[]).append(z[a])
            for hi,lo in pairs:
                dif={k:z[hi][k]-z[lo][k] for k in z[hi]}
                for k in ["D","L","currentF","currentE","currentC","alignedF","alignedE"]:
                    dif[k+"_wins"]=z[hi][k]*(1-z[lo][k]);dif[k+"_losses"]=z[lo][k]*(1-z[hi][k])
                    assert np.allclose(dif[k],dif[k+"_wins"]-dif[k+"_losses"])
                buckets.setdefault(hi+"-"+lo,[]).append(dif)
    masks=p.masks(xs)
    v=np.asarray([x["version"]=="2" for x in info0])
    match=np.asarray([x["match"] for x in info0],bool)
    masks.update(v2=v,v3=~v,match=match,mismatch=~match)
    report={}
    for k,values in buckets.items():
        q=report[k]=p.all_panels(xs,p.combine(values),masks,seed=9572026,subset=MAIN)
        print(k,{t:round(q["all"]["levels"][t]["mean"],2) for t in MAIN[:8]},flush=True)
    st.export(st.RESULTS/"957"/(tag+".json"),dict(pins=pins,fits=fit,models=models,seeds=seeds,rule=rule,
              families=families,report=report,cost=cost,job=os.environ["SLURM_JOB_ID"]))
if __name__=="__main__":main(*sys.argv[1:])

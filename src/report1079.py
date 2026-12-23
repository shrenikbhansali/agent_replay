"""Separate numerical repeatability, optimizer order and acquisition on fixed geographic tests."""
from pathlib import Path
import sys,os,itertools,sqlite3
import numpy as np
import report1066 as b
import ordering1079b as task
from report1066 import c,p,d,read,sha,hx,st
HERE=Path(__file__).resolve()
def artifacts(study,m,s,a,src):
    z=b.load(study,m,s,a,src)
    proof=read(c.dest(study,m,s,a)/"checked.json")
    f=c.folder(study,m,s,a,proof["gpu"])
    seal=read(f/"sealed.json")
    assert seal["design"]==z["details"]
    weights=f/"adapter.safetensors"
    src.update(c.pins([weights]))
    return z,seal,sha(weights),read(f/"generations.json")
def audit(m,s,rule,arms,src):
    prior=b.load(1066,m,s,"Matched",src)
    proof=read(c.dest(1066,m,s,"Matched")/"checked.json")
    initial=c.folder(1066,m,s,"Matched",proof["gpu"])/"adapter.safetensors"
    ih=sha(initial)
    ikey=str(initial.relative_to(task.ROOT))
    original,log,h,raw=artifacts(1067,m,s,"Strong_"+rule,src)
    assert log["sig"]["files"][ikey]==ih
    assert all(v==prior["design"][k] for k,v in original["details"]["evaluations"].items())
    result=dict(Original=original)
    proof=dict(original=h,start=ih,reference=log["steps"],cost=original["cost"],checks={})
    same={};unique={log["steps"]}
    for a in arms:
        z,r,after,new=artifacts(1079,m,s,rule+"_"+a,src)
        assert r["sig"]["initial"]==r["sig"]["files"][ikey]==ih
        assert z["padded"]==original["padded"] and z["cost"]==original["cost"]
        info=z["details"];n=z["cost"]["steps"]
        assert info["base"]==original["details"] and info["reference"]==log["steps"]
        assert same.setdefault("batches",info["batches"])==info["batches"]
        assert sorted(info["positions"])==list(range(n))
        assert info["order"]==r["steps"]
        assert (a=="Identity")==bool(info["order"]==log["steps"])
        if a!="Identity":
            assert info["order"] not in unique
            unique.add(info["order"])
        record=proof["checks"][a]=dict(adapter=after,equal_adapter=(after==h),batches=info["batches"],
                order=info["order"],panels={},seconds=z["seconds"],train=z["train"])
        assert set(new)==set(raw)
        for name,x in new.items():
            t=raw[name];count=len(t)
            assert count==len(x)
            countdiff=sum(v!=u for v,u in zip(x,t))
            same_hash=hx(t)==hx(x)
            assert (not countdiff)==same_hash
            left=np.array(z["panels"][name]["grades"]["pixel"])
            right=np.array(original["panels"][name]["grades"]["pixel"])
            record["panels"][name]=dict(outputs=hx(x),equal_hash=same_hash,generations=count,changed=countdiff,
                      pixel_grade_changes=int(np.sum(left!=right)))
        result[a]=z
    return result,proof
def dispersion(keys,tabs):
    chosen=[k for k in tabs if k!="Identity"];n=len(chosen)
    bc=st.Paired(keys,seed=10792026)
    design=bc.group@bc.w.T
    assert np.allclose(design.sum(0),1.)
    def pivot(k):
        return np.stack([b.combine(tabs[a]["panels"])[k]["pixel_all"] for a in chosen])
    x,y=pivot("Dual"),pivot("Alias")
    def draws(z):return np.column_stack((z.mean(1),z@design))*100
    def ci(v):
        lo,hi=np.quantile(v[1:],[.025,.975])
        return dict(mean=st.rounded(v[0]),lo=st.rounded(lo),hi=st.rounded(hi))
    dx,dy=draws(x),draws(y)
    levels=dict(labels=chosen,passed95=int(sum(dx[:,0]>=95)),n=n,draws=bc.info)
    pairs=list(itertools.combinations(range(n),2))
    spread={}
    for k,z,v in (("Dual",x,dx),("Alias",y,dy)):
        doc=levels[k]=dict(scores=st.rounded(v[:,0]),low=chosen[int(np.argmin(v[:,0]))],high=chosen[int(np.argmax(v[:,0]))])
        if pairs:
            dist=np.mean([np.abs(v[i]-v[j]) for i,j in pairs],axis=0)
            diff=np.mean([np.abs(z[i]-z[j]) for i,j in pairs],axis=0)
            spread[k]=np.ptp(v,axis=0),dist
            doc.update(range=ci(spread[k][0]),mean_pair_difference=ci(dist),mean_pair_disagreement=bc(diff))
        if "Reverse" in chosen:doc["reverse_effect"]=ci(v[chosen.index("Reverse")]-v[0])
        if "Identity" in tabs:
            r=b.combine(tabs["Identity"]["panels"])[k]["pixel_all"]
            doc.update(identity=bc(r),identity_effect=bc(r-z[0]),identity_disagreement=bc(np.abs(r-z[0])))
    if pairs:levels.update(range_difference=ci(spread["Alias"][0]-spread["Dual"][0]),
                            pair_difference=ci(spread["Alias"][1]-spread["Dual"][1]))
    return levels
def main(tag,mm,ss,rule,aa):
    models,seeds,arms=[u.split(",") for u in (mm,ss,aa)]
    assert all(k and len(set(k))==len(k) for k in (models,seeds,arms))
    assert set(arms)<=set(task.ARMS) and "Identity" in arms
    groups,refs=d.checked()
    keys=[x["key"] for x in groups["Dual"]]
    assert len(keys)==len(set(keys))==200 and d.cells("Alias")==((0,2),(2,0),(1,2),(2,1))
    src={**b.pins(),**c.pins([HERE,task.HERE,task.DOC,task.old.HERE,task.old.DOC])}
    results={};fits=[];bins={};checks={}
    for m,s in itertools.product(models,seeds):
        label=m+"_"+s;fits.append([m,s])
        tables,checks[label]=audit(m,s,rule,arms,src)
        comparisons=[(a,"Original") for a in ("Identity","Reverse","Rotate") if a in arms]
        b.evaluate(tables,bins,comparisons)
        results[label]=dispersion(keys,tables)
        print(label,results[label]["Dual"]["scores"],results[label]["Alias"]["scores"],flush=True)
    report=b.summaries(groups,bins)
    st.export(st.RESULTS/"1079"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,
              checks=checks,fits=fits,rule=rule,arms=arms,report=report,orders=results))
if __name__=="__main__":main(*sys.argv[1:])

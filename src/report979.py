"""Estimate the recall trade-off on exactly the same source calls and histories."""
import os,sys
from pathlib import Path
import numpy as np
import report972 as ref
import report974 as direct
from report974 import data,st,p

def pairs(arms):
    q=[]
    for a in arms:
        if a.endswith("_Cross"):
            lang,plan,_=a.split("_")
            q.extend((a,lang+"_"+plan+"_"+kind) for kind in ("Match","Solo","Mix"))
            q.extend((a,lang+"_"+b+"_Cross") for b in ("Anchor","Twin","Lean") if plan!=b and
                   ["Anchor","Twin","Lean","Old"].index(plan)>["Anchor","Twin","Lean","Old"].index(b))
            if lang!="Auto":q.append((a,"Auto_"+plan+"_Cross"))
            q.extend((a,b) for b in ("Auto_Conflict","Auto_Agreement","Solo","Once","Cross"))
        if a.endswith("_Match"):q.append((a,"Auto_Agreement"))
        if a.endswith("_Mix"):q.append((a,a[:-3]+"Match"))
    return [(a,b) for a,b in q if b in arms and a!=b]
def verify(d):
    collect=None;groups={};weights={}
    for a,z in d.items():
        info=z["details"]
        if collect is None:collect=info["collect"]
        assert info["collect"]==collect
        if a.count("_")!=2:continue
        lang,plan,kind=a.split("_")
        count=collect["covered"]
        assert z["cost"]["mass"]==count and z["cost"]["n"]==z["cost"]["nonzero"]
        if plan in ("Lean","Old"):
            assert z["cost"]["n"]==count and info["exposure"]["D"]==count//2
        else:
            assert info["exposure"]["D"]==count
        if kind=="Mix":continue
        key=lang,plan
        assert groups.setdefault(key,info["targets"])==info["targets"]
        if plan=="Anchor" and kind!="Solo":
            assert weights.setdefault(key,(z["cost"],info["words"]))==(z["cost"],info["words"])
    return collect

def main(tag,ms,ss,aa,basics="B"):
    models,seeds,arms,controls=(q.split(",") for q in (ms,ss,aa,basics))
    assert all(len(set(q))==len(q) for q in (models,seeds,arms,controls))
    src={str(f.relative_to(st.ROOT)):st.sha(f) for f in (Path(__file__),Path(ref.__file__),Path(direct.__file__),
         Path(p.__file__),Path(st.__file__),ref.f.MANIFEST,data.OUT/"checked.json")}
    meta=ref.f.read(ref.f.MANIFEST)
    assert ref.f.pins()==meta["pins"]
    natural=meta["content"]["events"]
    pair=[natural[x["index"]] for x in meta["content"]["selected"]]
    main=data.verified()["dev_eval"]
    records={"main":main,"all":natural,"joint":pair,"legacy":main}
    bins={k:{} for k in records};fits=[];cost={};same=None;proof={}
    for m in models:
        for s in seeds:
            fits.append((m,s));temp={k:{} for k in records}
            verified={};ref_ids=None
            for a in arms:
                if a.count("_")==2:study=979
                elif a.startswith(("Auto_","Human_")):study=974
                else:study=976
                z=verified[a]=st.check(study,m,s,a,src)
                w=st.check(975,m,s,a,src) if study==974 else z["memory"]
                ids=(z["details"]["eval_hash"]["current"],z["details"]["eval_hash"]["legacy"],w["ids"])
                if ref_ids is None:ref_ids=ids
                assert ids==ref_ids
                if same is None:same=z["current"]["info"]
                assert z["current"]["info"]==same
                cost["_".join([m,s,a])]=dict(**z["cost"],padded=z["padded"],prep_train_s=z["prep_train_s"],
                       seconds=z["seconds"]+(w["seconds"] if study==974 else 0))
                temp["main"][a]=direct.metrics(z)
                temp["legacy"][a]={k:temp["main"][a][k] for k in ("D","L","both")}
                vals=ref.features(w)
                for k in ("all","joint"):
                    temp[k][a]={q:v for q,v in vals[k].items() if q.split("/")[-1] in ("exact","reconciled","slot","carry","edited")}
            sig=verify(verified)
            for a in controls:
                if a=="B":z=st.check(943,m,s,a,src)["dev_eval"]
                else:
                    z=st.check(944,m,s,a,src)
                    if a.startswith("A"):
                        assert z["info"]["collect"]==sig
                    cost["_".join([m,s,a])]=z["cost"]
                y=np.asarray(z["grades"]["strict"],float)
                assert y.shape==(730,4)
                temp["legacy"][a]={"D":y[:,0],"L":y[:,3],"both":y[:,0]*y[:,3]}
            # Check literal equality of replay membership with 944 AT if available, even if not in the report.
            if (st.RESULTS/"944"/m/s/"AT"/"checked.json").exists():
                assert sig==st.check(944,m,s,"AT",src)["info"]["collect"]
                proof[m+"_"+s]=sig["targets"]
            for k,fitscores in temp.items():
                for a,t in fitscores.items():bins[k].setdefault(a,[]).append(t)
                dif=pairs(arms)
                if k=="legacy":dif.extend((a,base) for a in arms for base in controls)
                for a,b in dif:
                    t={q:y-fitscores[b][q] for q,y in fitscores[a].items()}
                    bins[k].setdefault(a+"-"+b,[]).append(t)
    result={}
    for k,bin in bins.items():
        o=result[k]={};rows=records[k]
        dialog=[x["dialogue"] for x in rows];service=[x["service"] for x in rows]
        if k=="main":
            focus=direct.FOCUS;filters=p.masks(rows);filters["match"]=np.asarray([x["match"] for x in same],bool)
            filters["mismatch"]=~filters["match"]
        else:
            filters={"all":np.ones(len(rows),bool)}
            focus=["D","L","both"] if k=="legacy" else [x+"/exact" for x in ref.f.VIEWS]
        for a,values in bin.items():
            full=p.combine(values)
            slim={name:full[name] for name in focus}
            z=o[a]={q:p.batch(dialog,mask,full if q=="all" else slim,seed=9792026) for q,mask in filters.items()}
            z["by_service"]=p.bygroup(service,slim)
            print(k,a,{name:round(z["all"]["levels"][name]["mean"],2) for name in focus[:12]},flush=True)
    st.export(st.RESULTS/"979"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,arms=arms,
          controls=controls,cost=cost,matched_AT=proof,report=result))
if __name__=="__main__":main(*sys.argv[1:])

"""Fixed-history transfer and semantic rename contrasts. Reuses no raw generations."""
import numpy as np
import sys
from pathlib import Path
import cxstats as st

def matrices(items,metric,view_names):
    return {v:np.stack([d["grades"][metric] for d in items]).astype(float)[:,:,i]
                for i,v in enumerate(view_names)}

def summarize940(hist):
    rows=[d for x in hist for d in x.values()]
    r=rows[0]
    assert all(d["positions"]==r["positions"] and d["drops"]==0 for d in rows)
    labels=[q[0] for q in r["positions"]]
    assert len(set(labels))==48 and len(labels)==267
    panels={}
    masks={"all":np.ones(267,bool)}
    for k in ["nonempty","identity","mutation","error_reply"]:
        assert all(d["grades"][k]==r["grades"][k] for d in rows)
        masks[k]=np.array(r["grades"][k],bool)[:,0]
    masks["first_in_script"]=np.array([(j==0 and t==0) for _,t,j,n in r["positions"]])
    masks["later"]=~masks["identity"]
    masks["no_error"]=~masks.pop("error_reply")
    arms=list(hist[0])
    raw={}
    for a in arms:
        items=[d[a] for d in hist]
        raw[a]={}
        for k in ("success","method_success","exact","method","keys","dispatched","format","old","stopped"):
            raw[a].update({k+"_"+v:x for v,x in matrices(items,k,"NFS").items()})
        for v in "NFS":
            assert (raw[a]["success_"+v]>=raw[a]["exact_"+v]).all()
            assert (raw[a]["method_success_"+v]<=raw[a]["success_"+v]).all()
        raw[a]["F-N"]=raw[a]["success_F"]-raw[a]["success_N"]
        raw[a]["S-F"]=raw[a]["success_S"]-raw[a]["success_F"]
    for a,b in [("B","Cold"),("T","B"),("U","B"),("U","T"),("U","Cold")]:
        if a in arms and b in arms:
            raw[a+"-"+b]={k:z-raw[b][k] for k,z in raw[a].items()}
    for name,mask in masks.items():
        p=st.Paired(labels,mask,seed=9402026)
        panels[name]=dict(info=p.info,levels={a:{k:p(z) for k,z in d.items()} for a,d in raw.items()})
    return panels

def summarize941(hist):
    rows=[d for x in hist for d in x.values()]
    r=rows[0]
    assert all(d["tools"]==r["tools"] and d["stale"]==r["stale"] and d["views"]==r["views"] for d in rows)
    labels=r["tools"]
    assert len(set(labels))==31 and len(labels)==162
    arms=list(hist[0]);raw={}
    for a in arms:
        items=[d[a] for d in hist]
        raw[a]={}
        for k in ("exact","legacy","keys","method","values","valid","map","automatic","auto_changed","auto_wrong","obsolete_exact"):
            views=matrices(items,k,r["views"])
            raw[a].update({k+"_"+v:x for v,x in views.items()})
            for h,l in [("M","O"),("Mtool","Otool"),("V","W"),("E","M"),("J","M")]:
                raw[a][k+"_"+h+"-"+l]=views[h]-views[l]
    for a,b in [("T","B"),("U","B"),("U","T")]:
        if a in arms and b in arms:raw[a+"-"+b]={k:z-raw[b][k] for k,z in raw[a].items()}
    panels={}
    for name,mask in [("novel",np.ones(162,bool)),("retrieved",np.array(r["stale"])==1),("other",np.array(r["stale"])==0)]:
        p=st.Paired(labels,mask,seed=9412026)
        panels[name]=dict(info=p.info,levels={a:{k:p(z) for k,z in d.items() if name=="novel" or k.endswith(("_E","_M","E-M"))} for a,d in raw.items()})
    return panels

def main(study,dst,modellist,seedlist,armlist):
    models=modellist.split(",");seeds=list(map(int,seedlist.split(",")));arms=armlist.split(",")
    analyze={940:summarize940,941:summarize941}[int(study)]
    pins={};tables={};packed=[]
    for m in models:
        history=[{a:st.check(study,m,seeds[0] if a=="Cold" else s,a,pins) for a in arms} for s in seeds]
        tables[m]=analyze(history);packed.extend(history)
    tables["equal_model"]=analyze(packed)
    for m,results in tables.items():
        key="novel" if study=="941" else "all"
        endpoint="exact_M-O" if study=="941" else "success_F"
        print(m,endpoint,{k:round(v[endpoint]["mean"],3) for k,v in results[key]["levels"].items()})
    st.export(dst,dict(models=models,seeds=seeds,arms=arms,pins=pins,reports=tables,
            analysis={f.name:st.sha(f) for f in [Path(__file__),Path(st.__file__)]}))
if __name__=="__main__":main(*sys.argv[1:])


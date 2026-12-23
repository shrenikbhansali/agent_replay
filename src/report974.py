"""Study 974 matched marginal checks, subgroup bootstrap and transition tables.
Report 975 uses the identical arm naming scheme and contrast generator.
"""
from pathlib import Path
import os,sys
import numpy as np
import cxpanel as p
import cxstats as st
import dialog942 as data

FOCUS=["X","C","X-C","E","F","E-F","X-F","M","A","D","L","joint","validX","alignedX","shownX","alignedE"]
BASE=("B","AT","AS","AU","AD","U","T","Cold")
def contrasts(arms):
    pairs=[]
    for lang in ("Auto","Human"):
        for hi,lo in [("Conflict","Agreement"),("Independent","Agreement"),("Conflict","Independent"),
                      ("Tenth","Agreement"),("Quarter","Agreement"),("Conflict","Tenth"),("Conflict","Quarter")]:
            pairs.append((lang+"_"+hi,lang+"_"+lo))
        for hi in ("Conflict","Agreement","Independent"):
            for lo in BASE:pairs.append((lang+"_"+hi,lo))
    for suffix in ("Agreement","Independent","Conflict"):
        pairs.append(("Auto_"+suffix,"Human_"+suffix))
    pairs.extend([(a,"B") for a in BASE if a!="B"])
    pairs.extend([(a,"AT") for a in ("AU","AD","AS","U","T")])
    return [(a,b) for a,b in pairs if a in arms and b in arms]

def metrics(z):
    before=z["legacy"];after=z["current"]
    assert before["views"]=="DL" and after["views"]=="FCEAXM"
    out=dict(zip("DL",np.asarray(before["grades"]["strict"],float).T,strict=True))
    for k,v in {"":"exact","aligned":"reconciled","method":"method","valid":"well_formed_schema",
                 "shown":"demo_only","demoKey":"demo_key","anywhere":"demo_key_anywhere",
                 "demoMethod":"demo_method","values":"value_bag","keys":"keys",
                 "parse":"valid","historical":"old_exact","stop":"stopped"}.items():
        for view,row in zip(after["views"],np.asarray(after["grades"][v],float).T,strict=True):
            out[k+view]=row
    for v in after["views"]:
        out["binding"+v]=out["aligned"+v]-out[v]
        assert np.all(out[v]<=out["valid"+v])
    assert np.all(out["shownF"]==0)
    out["joint"]=np.prod([out[k] for k in after["views"]],axis=0)
    out["both"]=out["L"]*out["D"]
    out["total"]=out["joint"]*out["both"]
    out["any"]=np.max([out[k] for k in after["views"]],axis=0)
    assert all(y.shape==(730,) and np.isin(y,[0,1]).all() for y in out.values())
    for key in ("X-C","X-F","E-F","X-E","X-A","A-C","A-F","E-C","M-C","M-X","C-F","C-L","F-D","E-L"):
        a,b=key.split("-")
        # The old D and L were graded under the original strict vocabulary.
        # They have no four-version repair or demonstration-only diagnostics.
        prefixes=[""] if b in "DL" else ["","aligned","binding","valid","shown"]
        for prefix in prefixes:out[prefix+key]=out[prefix+a]-out[prefix+b]
    return out

def transitions(z,t):
    y={k:z[k]-t[k] for k in z}
    for k in ["X","C","A","E","M","F","D","L","joint","total"]:
        y[k+"_won"]=z[k]*(1-t[k]);y[k+"_lost"]=t[k]*(1-z[k])
        assert np.all(y[k]==y[k+"_won"]-y[k+"_lost"])
    for k in ["X","C","A","E","M","F"]:
        def parts(x):return [x[k],x["binding"+k],1-x["aligned"+k]]
        counts=[]
        for j,a in enumerate(parts(t)):
            for i,b in enumerate(parts(z)):
                y[k+f"_from{j}to{i}"]=a*b
                counts.append(a*b)
        assert np.all(np.sum(counts,axis=0)==1)
    return y

def verify_pair(arms,obs):
    # Both allocation endpoints must have the same physical and positive support sizes.
    common=None
    for a in arms:
        row=obs[a]
        if a in BASE:continue
        sig=row["details"];stat=sig["collect"]
        assert stat["accepted"]==stat["covered"]==row["cost"]["mass"]
        assert stat["observed"]==733 and stat["by_view"]=={"D":0,"F":0,"R":0,"L":stat["accepted"]}
        if common is not None:assert common==stat
        common=stat
        ratio=4 if a.endswith(("_Independent","_Tenth","_Quarter")) else 2
        assert row["cost"]["nonzero"]==ratio*stat["accepted"]
        assert row["cost"]["n"]==4*stat["accepted"]
        for k,name in [("inp","twice_input"),("out","twice_output")]:
            assert row["cost"][k]==2*sig[name]
    for a,b in contrasts(arms):
        if a in BASE or b in BASE or a.split("_")[0]!=b.split("_")[0]:continue
        t=obs[a];r=obs[b]
        for k in ["collect","targets","dictionary","common","twice_input","twice_output"]:
            assert t["details"][k]==r["details"][k],(a,b,k)
        assert t["details"]["step_hash"]!=r["details"]["step_hash"]
        assert t["padded"]==r["padded"]
        assert all(t["cost"][k]==r["cost"][k] for k in t["cost"] if k!="nonzero")
    return common

def unmatched(b,info,d):
    old=b["books"]["0"];know={}
    for method,item in old.items():
        dom,name=method.split(".")
        ops,keys=know.setdefault(dom,(set(),set()))
        ops.update([name,d[dom]["method"][name]])
        keys.update(item["fields"])
        keys.update(d[dom]["field"][role] for role in item["fields"])
    def ok(x,t,strict):
        m=x["action"];dom,name=m.split(".");target=b["books"][t][m]
        now=target["action"].split(".")[1];values=target["fields"]
        ops,keys=know[dom]
        if strict:return now not in ops and all(values[r] not in keys for r in x["args"])
        return now not in (name,d[dom]["method"][name]) and all(values[r] not in (r,d[dom]["field"][r]) for r in x["args"])
    archive={x["key"]:x for x in b["archive"]}
    def keep(x,w,strict):
        other="2" if w["version"]=="3" else "3"
        return ok(x,w["version"],strict) and all(ok(archive[k],other,strict) for k in w["retrieved"])
    return {k:np.asarray([keep(x,z,strict) for x,z in zip(b["dev_eval"],info,strict=True)],bool)
            for k,strict in [("disjoint",True),("role",False)]}

def main(tag,ms,ss,aa):
    models,seeds,arms=(u.split(",") for u in (ms,ss,aa))
    assert all(len(y)==len(set(y)) and y for y in (models,seeds,arms))
    b=data.verified()
    xs=b["dev_eval"]
    files=(Path(__file__),Path(p.__file__),Path(st.__file__),data.OUT/"checked.json",
           st.ROOT/"notes/974_overlap.md")
    src={str(f.relative_to(st.ROOT)):st.sha(f) for f in files}
    bins={};fits=[];cost={};info=None;overlaps={};confirmation={}
    for m in models:
        for s in seeds:
            fits.append([m,s])
            obs={};y={};same=None
            for a in arms:
                z=obs[a]=st.check(974,m,s,a,src)
                t=y[a]=metrics(z)
                if info is None:info=z["current"]["info"]
                assert info==z["current"]["info"]
                if same is None:same=z["details"]["eval_hash"]
                assert same==z["details"]["eval_hash"]
                cost["_".join([m,s,a])]=dict(**z["cost"],**{k:z[k] for k in ("seconds","prep_train_s","padded","peak")},
                    ids=z["details"].get("common"),inputs=sum(z[k]["inputs"] for k in ("current","legacy")),
                    outputs=sum(z[k]["outputs"] for k in ("current","legacy")))
                bins.setdefault(a,[]).append(t)
            stat=verify_pair(arms,obs)
            if stat and (st.RESULTS/"944"/m/s/"AT"/"checked.json").exists():
                base=st.check(944,m,s,"AT",src)
                assert base["info"]["collect"]==stat
                confirmation[m+"_"+s]=stat["targets"]
            for a,k in contrasts(arms):
                bins.setdefault(a+"-"+k,[]).append(transitions(y[a],y[k]))
        if any(a.startswith("Auto_") for a in arms):
            cross=st.check(973,m,"97301","Alias",src)["crosswalk"]
            overlaps[m]=unmatched(b,info,cross)
    masks=p.masks(xs)
    match=np.asarray([x["match"] for x in info],bool)
    ver=np.asarray([x["version"]=="2" for x in info],bool)
    masks.update(v2=ver,v3=~ver,match=match,mismatch=~match)
    custom={}
    if overlaps:
        for name in ("disjoint","role"):
            joint=np.logical_and.reduce([overlaps[m][name] for m in models])
            if joint.any():masks[name]=joint
    report={}
    for k,values in bins.items():
        vals=p.combine(values)
        r=report[k]=p.all_panels(xs,vals,masks,seed=9742026,subset=FOCUS)
        if overlaps:
            custom[k]={}
            for m in models:
                sel=np.asarray([v[0]==m for v in fits])
                cols={k:vals[k][sel] for k in FOCUS}
                custom[k][m]={q:p.batch([x["dialogue"] for x in xs],mask,cols,seed=9742026)
                              for q,mask in overlaps[m].items() if mask.any()}
        print(k,{q:round(r["all"]["levels"][q]["mean"],2) for q in FOCUS},flush=True)
    st.export(st.RESULTS/"974"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,arms=arms,
              report=report,cost=cost,overlap=custom,matched_AT=confirmation))
if __name__=="__main__":main(*sys.argv[1:])

"""Read all 511 preserved demonstrations and independently aggregate map execution by transfer direction."""
import os,sys,sqlite3,itertools
from pathlib import Path
import numpy as np
import dedup1101 as t
from dedup1101 import full,base,rule,c,read,hx,sha,ROOT,mat
import report1066 as b
from report1066 import p,st
import report1099 as prior
HERE=Path(__file__).resolve()
def features(body):
    panel=body["panels"];u=b.combine(panel);v=u["Dual"];a=u["Alias"]
    out={key:v[key] for key in ("copy_X","pixel","pixel_X","pixel_M","pixel_AA","pixel_AB","pixel_BA","pixel_BB",
        "pixel_all","pixel_all16","pixel_allX","valid","exact_all","other_pixel_X","wrong_nonempty","parse_fail","display")}
    assert np.array_equal(out["pixel_X"],(v["pixel_AB"]+v["pixel_BA"])/2)
    assert np.array_equal(out["copy_X"],v["wrong_geo_X"])
    assert b.d.MAIN==((0,0),(0,1),(1,0),(1,1))
    raw=panel["Dual"]["grades"]
    for key in ("copy","other_pixel","valid","wrong_nonempty","parse_fail","pixel","display","geo"):
        scores=np.asarray(raw[key],float).reshape(200,2,4)
        for j,name in enumerate(("AA","AB","BA","BB")):
            val=scores[:,:,j].mean(1)
            assert np.array_equal(out.setdefault(key+"_"+name,val),val)
    out.update(C=a["pixel_all"],AC=a["pixel_allM"],BC=a["pixel_allX"],single=u["Single"]["pixel_all"])
    return out
def obtain(m,mode,order,z,src,fixed,controls):
    name=mode+("_"+order if order!="Original" else "")
    old=name=="Full"
    study=1099 if old else 1101
    a="G_olmo7_Full" if old else name
    s=t.SEED
    y=b.load(study,m,s,a,src)
    ck=read(c.dest(study,m,s,a)/"checked.json")
    folder=c.folder(study,m,s,a,ck["gpu"]);seal=read(folder/"sealed.json")
    assert seal["hashes"]==t.assets(folder) and seal["sig"]["arm"]==a
    assert y["steps"]==seal["steps"] and y["details"]==seal["details"] and y["initial"]==seal["initial"]
    assert seal["sig"]["job_lock"]==z["job"] and seal["sig"]["study"]==1095
    src.update(seal["hashes"])
    for f in ([full.HERE,full.DOC,base.HERE,mat.HERE] if old else [full.HERE,full.DOC,base.HERE,mat.HERE,t.HERE,t.DOC]):
        assert seal["sig"]["files"][str(f.relative_to(ROOT))]==sha(f)
    info=y["details"];cost=y["cost"]
    assert y["padded"]==seal["bill"]["padded"] and cost==info["cost"]
    for col in ("initial","padded"):assert fixed.setdefault(col,y[col])==y[col]
    for col in ("n","tests","physical","answers","full_order","unique"):assert fixed.setdefault(col,info[col])==info[col]
    for col in ("n","steps","inp","out"):assert fixed.setdefault("cost_"+col,cost[col])==cost[col]
    idx=prior.order("G",z,s,None)
    assert info["full_order"]==hx(idx)
    sched=t.split_steps(idx,order)
    weights,ties=t.decisions(z,mode)
    assert cost["n"]==1024 and cost["steps"]==64
    assert sum(map(sum,weights))==cost["mass"] and cost["nonzero"]==sum(bool(w0) for row in weights for w0 in row)
    mask=[sum(sum(weights[i]) for i in block) for block in sched]
    defaults=[]
    for block in sched:
        defaults.append([z["design"]["targets"][4*i+j] for i in block for j,x in enumerate(weights[i]) for _ in range(int(2*x))])
    case=controls.setdefault(str(int(cost["mass"])),{})
    assert case.setdefault("step_labels",hx(defaults))==hx(defaults)
    assert case.setdefault("step_mass",mask)==mask
    times=sorted((i,j) for j,block in enumerate(sched) for i in block if i in t.TIES)
    if old:
        assert info["assignment"]==hx([z["masks"][t.TEACHER][i] for i in idx]) and info["mass"]==mask
    else:
        assert info["schedule"]==hx(sched) and info["step_mass"]==mask and info["allocation"]==hx(weights)
        assert info["ties"]==ties and info["steps_of_ties"]==[list(v) for v in times]
        assert case.setdefault("tokens",info["retained"])==info["retained"]
        assert len(seal["sig"]["ties"])==5 and fixed.setdefault("duplicates",seal["sig"]["ties"])==seal["sig"]["ties"]
    return features(y),dict(gpu=ck["gpu"],cpu=ck["cpu"],steps=y["steps"],cost=cost,train=y["train"],seconds=y["seconds"],
        duplicate_credit=ties,locations=times,adapter=sha(folder/"adapter.safetensors"))
def main(tag,mm,arms="First,Last,Full",orders="Original"):
    models,aa,how=[o.split(",") for o in (mm,arms,orders)]
    if arms=="Grid":aa=["Last"]+list(t.MODES[5:])+["First"]
    assert {"First","Last"}<=set(aa) and set(aa)<=set(t.MODES)
    assert all(len(x)==len(set(x))>0 for x in (aa,models,how))
    z,lock=base.lock(1095);task,_=b.d.checked()
    src=c.pins([lock,HERE,t.HERE,t.DOC,prior.HERE,full.HERE,full.DOC,base.HERE,rule.HERE,mat.HERE,
        mat.st.RESULTS/"1095/verified/olmo7.json",Path(b.__file__),Path(p.__file__),Path(st.__file__)])
    keys=[r["key"] for r in task["Dual"]]
    assert len(set(keys))==len(keys)==200
    fits=[];audits={};bins={}
    for m,how0 in itertools.product(models,how):
        fixed={};controls={};tables={};checks={}
        for u in aa:tables[u],checks[u]=obtain(m,u,how0,z,src,fixed,controls)
        fits.append([m,how0])
        if arms=="Grid":
            for j,a in enumerate(aa):assert checks[a]["duplicate_credit"]==[int(x) for x in format(j,"05b")]
            tables["Random"]={k:np.mean([tables[a][k] for a in aa],0) for k in tables[aa[0]]}
            for n in range(1,5):
                part=[a for a in aa if sum(checks[a]["duplicate_credit"])==n]
                tables["At"+str(n)]={k:np.mean([tables[a][k] for a in part],0) for k in tables[aa[0]]}
            for i,v in enumerate(t.TIES):
                pairs=[(aa[j+(1<<(4-i))],aa[j]) for j in range(32) if not j&(1<<(4-i))]
                assert len(pairs)==16
                tables["Effect"+str(v)]={k:np.mean([tables[a][k]-tables[g][k] for a,g in pairs],0) for k in tables[aa[0]]}
        for x,y in (("First","Last"),("First","Full"),("Full","Last"),("Split","Last"),("Split","Full"),("Full","Repeat"),("Random","Last")):
            if x not in tables or y not in tables:continue
            left=tables[x];right=tables[y]
            v={key:val-right[key] for key,val in left.items()}
            v.update(won=left["pixel_all"]*(1-right["pixel_all"]),lost=(1-left["pixel_all"])*right["pixel_all"])
            tables[x+"-"+y]=v
        for name,v in tables.items():bins.setdefault(name,[]).append(v)
        audits[m+"_"+how0]=dict(fixed=fixed,arms=checks,shared=controls)
        print(m,how0,[(a,round(100*tables[a]["pixel_all"].mean(),2)) for a in aa],flush=True)
    singles=[r["key"] for r in task["Single"]]
    assert len(set(singles))==len(singles)==100
    solo={a:p.batch(singles,np.ones(100,bool),{"single":np.stack([r["single"] for r in v])},seed=11012026)
          for a,v in bins.items()}
    def score(keep):
        if not keep:return None
        out={}
        for a,v in bins.items():
            mat=p.combine([{k:col for k,col in v[j].items() if k!="single"} for j in keep])
            assert all(col.shape==(len(keep),200) for col in mat.values())
            out[a]=p.batch(keys,np.ones(200,bool),mat,seed=11012026)
        return out
    report=score(list(range(len(fits))))
    other=score([i for i,k in enumerate(fits) if k[0]!="gr8"]) if "gr8" in models else None
    st.export(st.RESULTS/"1101"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,audits=audits,
        arms=aa,report=report,without_granite=other,single=solo))
if __name__=="__main__":main(*sys.argv[1:])

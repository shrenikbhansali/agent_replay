"""Paired tests for training history and channel mention order on 40 original Swatch objects."""
import os,sys,sqlite3
from pathlib import Path
import numpy as np
import mention1098 as t
import report1093 as base
from report1093 import c,b,w,d,p,st,read,sha,hx
HERE=Path(__file__).resolve()
SS="107301"
def old(f,m,a,src,part):
    seq=w.sequences(f,t.before.PANEL)
    if a=="Stock":
        _,tabs=base.origin(f,seq,m,src)
    else:
        arm=a if "_" in a else "Swatch_"+a
        z=b.load(1093,m,SS,arm,src,t.before)
        proof=read(c.dest(1093,m,SS,arm)/"checked.json")
        path=c.folder(1093,m,SS,arm,proof["gpu"])
        records=read(path/("executed_"+proof["cpu"]+".json"))
        tabs={n:base.add(f,seq[n],z["panels"][n]["Direct"],records) for n in seq}
    results={}
    for n,tab in tabs.items():
        assert [seq[n][8*i][0]["key"] for i,x in part]==[x["key"] for i,x in part]
        idx=[i for i,x in part]
        for key in ("success","opposite","valid","copy","object","edit"):
            v=np.array(tab["grades"][key],float).reshape(-1,8)[idx]
            results[n+"_"+key]=v.mean(1)
            if key=="success":results[n+"_all8"]=v.min(1)
    return results
def metrics(tab,families=t.NAMES):
    shape=(len(families),4,40,2,4)
    labels=tuple("family_"+s for s in families)
    nall="all"+str(32*len(labels))
    names=("valid","success","copy","opposite","edit","object","wrong_channels","reverse","opposite_channels")
    g={k:np.asarray(tab["grades"][k],float).reshape(shape) for k in names}
    assert all(np.isin(y,[0,1]).all() for y in g.values())
    assert np.array_equal(g["success"],g["object"]*g["edit"])
    assert np.array_equal(g["opposite"],g["opposite_channels"]*g["edit"])
    assert np.array_equal(g["valid"],g["object"]+g["opposite_channels"]+g["wrong_channels"])
    same=np.asarray([v[0]==v[1] for v in t.WAYS])
    assert t.WAYS==("FF","FB","BF","BB")
    use=same[None,:,None,None,None]
    g["cue"]=np.where(use,g["success"],g["opposite"])
    g["cue_channels"]=np.where(use,g["object"],g["opposite_channels"])
    results={}
    for k,v in g.items():
        u=v.mean((3,4))
        r=u.mean(0)
        results[k]=r.mean(0)
        results["same_"+k]=r[same].mean(0)
        results["different_"+k]=r[~same].mean(0)
        results["contrast_"+k]=r[same].mean(0)-r[~same].mean(0)
        if k in ("valid","success","copy","opposite","edit","cue"):
            for j,name in enumerate(t.WAYS):
                results[name+"_"+k]=r[j]
            for j,name in enumerate(labels):
                results[name+"_"+k]=u[j].mean(0)
                results[name+"_contrast_"+k]=u[j,same].mean(0)-u[j,~same].mean(0)
        if k in ("success","cue","cue_channels","valid"):
            eight=v.min((3,4))
            results[k+"_all8"]=eight.mean((0,1))
            results[k+"_all32"]=eight.min(1).mean(0)
            results[k+"_"+nall]=eight.min((0,1))
            if k in ("success","cue"):
                for j,name in enumerate(labels):results[name+"_"+k+"_all32"]=eight[j].min(0)
    assert np.all(results["cue_all32"]+results["success_all32"]<=1)
    return results
def obtain(m,a,src,f,part,inputs,common):
    z=b.load(1098,m,SS,a,src,t)
    proof=read(c.dest(1098,m,SS,a)/"checked.json")
    folder=c.folder(1098,m,SS,a,proof["gpu"])
    seal=read(folder/"sealed.json")
    assert seal["sig"]==t.context(m,SS,a)[-1]
    assert seal["design"]==z["design"]==common.setdefault("design",z["design"])
    docs=seal["design"]["forms"]
    assert docs["docs"]==t.documents() and docs["positions"]==[i for i,x in part]
    assert docs["groups"]==[x["key"] for i,x in part]
    assert docs["targets"]==hx([d.intended(*row) for row in inputs]*24)
    records=read(folder/("executed_"+proof["cpu"]+".json"))
    tab=base.add(f,inputs*24,z["panels"]["forms"]["Direct"],records)
    result=metrics(tab)
    orig=old(f,m,a,src,part)
    assert not set(result)&set(orig)
    result.update(orig)
    for k in ("copy","valid","success","opposite","cue","edit"):
        assert np.allclose(result[k],np.mean([result["family_"+name+"_"+k] for name in t.NAMES],0))
        assert np.allclose(result["contrast_"+k],np.mean([result["family_"+name+"_contrast_"+k] for name in t.NAMES],0))
    for k in ("success","valid","copy","opposite","edit","object"):
        result["vs_original_"+k]=result[k]-result["test_"+k]
        result["vs_reword_"+k]=result[k]-result["word_"+k]
    return result,dict(gpu=proof["gpu"],cpu=proof["cpu"],weight=seal["sig"]["weight"],
                seconds=z["seconds"],calls=z["calls"],outputs=tab["outputs"])
def main(tag,mm,aa="Left,Right"):
    models,arms=[v.split(",") for v in (mm,aa)]
    assert all(len(y)==len(set(y))>0 for y in (models,arms)) and set(arms)<=set(t.ARMS)
    f=d.checked();part=t.units(f)
    inputs=[(x,j,0,cur,prev,0) for i,x in part for j in (0,1) for cur,prev in d.PROFILES]
    assert len(inputs)==320
    groups=[x["key"] for i,x in part];src={**b.pins(),**c.pins([HERE,t.HERE,t.DOC,base.HERE,t.before.HERE,
                                              t.before.DOC,t.stem.HERE,t.stem.DOC,base.intro.HERE])}
    audits={};bins={}
    for m in models:
        common={};tables={};checks={}
        for a in arms:
            tables[a],checks[a]=obtain(m,a,src,f,part,inputs,common)
        for stem in ("","Strict_"):
            L,R=stem+"Left",stem+"Right"
            if not {L,R}<=set(arms):continue
            avg=stem+"Mean"
            tables[avg]={k:(val+tables[R][k])/2 for k,val in tables[L].items()}
            for x,y in [(L,R),(stem+"Blend",avg),(stem+"Soft",avg),(avg,"Stock"),(stem+"Blend","Stock")]:
                if x in tables and y in tables:
                    tables[x+"-"+y]={k:val-tables[y][k] for k,val in tables[x].items()}
        for a,v in tables.items():bins.setdefault(a,[]).append(v)
        audits[m]=dict(fixed=common,checks=checks)
        print(m,[(a,round(100*tables[a]["contrast_success"].mean(),3)) for a in arms],flush=True)
    report={a:p.batch(groups,np.ones(40,bool),p.combine(vals),seed=10982026) for a,vals in bins.items()}
    st.export(st.RESULTS/"1098"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],models=models,arms=arms,
             groups=groups,pins=src,report=report,audits=audits))
if __name__=="__main__":main(*sys.argv[1:])


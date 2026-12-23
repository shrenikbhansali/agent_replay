"""Paired reading tests controlling all semantic crossings and each marginal description."""
import os,sys,sqlite3
from pathlib import Path
import numpy as np
import orientation1100 as t
import report1098b as language
from report1098b import base,c,b,p,st,w,d,hx,sha,read
HERE=Path(__file__).resolve()
def inspect(tabs,names):
    vals=language.metrics(tabs,names)
    vals["inverse"]=(vals["different_success"]+vals["same_opposite"])/2
    vals["unknown"]=1-vals["cue"]-vals["inverse"]
    assert np.allclose(vals["unknown"],1-vals["success"]-vals["opposite"])
    assert np.all(vals["unknown"]>=-1.e-8)
    assert np.allclose(vals["cue"],(vals["same_success"]+vals["different_opposite"])/2)
    assert np.allclose(vals["success"],np.mean([vals["family_"+k+"_success"] for k in names],0))
    return vals
def audit(m,s,a,src,f,data,part,checks):
    z=b.load(1100,m,s,a,src,t)
    proof=read(c.dest(1100,m,s,a)/"checked.json")
    folder=c.folder(1100,m,s,a,proof["gpu"])
    seal=read(folder/"sealed.json")
    assert (seal["sig"]["model"],seal["sig"]["seed"],seal["sig"]["arm"])==(m,s,a)
    for file in (t.HERE,t.DOC,t.rare.HERE,t.rare.DOC,t.mention.HERE,t.mention.DOC):
        assert seal["sig"]["files"][str(file.relative_to(t.ROOT))]==sha(file)
    info=z["details"];assert info==seal["details"]
    assert z["initial"]==seal["initial"] and z["padded"]==seal["bill"]["padded"] and z["steps"]==seal["steps"]
    selected=t.select(data,s);policy=t.fraction(selected,a)
    assert info["selected"]==hx(selected) and info["mixed"]==sum(policy) and info["policy"]==hx(policy)
    assert info["documents"]==t.documents()
    for name in ("selected","physical","targets","hist","cells","ids","calls","tests","prompts"):
        assert checks.setdefault(name,info[name])==info[name]
    for name in ("initial","padded"):
        assert checks.setdefault(name,z[name])==z[name]
    cost=z["cost"]
    assert cost["steps"]==128 and cost["n"]==2048 and cost["mass"]==1024
    assert cost["nonzero"]==(2048 if a=="Soft" else 1024)
    for tag in ("steps","n","mass","inp","out"):
        assert checks.setdefault("cost_"+tag,cost[tag])==cost[tag]
    rec=read(folder/("executed_"+proof["cpu"]+".json"))
    cells=[(x,j,0,cur,prev,0) for i,x in part for j in (0,1) for cur,prev in d.PROFILES]
    out={}
    for n,names,docs in (("familiar",t.FAMILIES,t.documents()),("forms",t.mention.NAMES,t.mention.documents())):
        seq=cells*(len(names)*4)
        spec=info["tests"][n]
        assert spec["targets"]==hx([d.intended(*row) for row in seq])
        assert spec["docs"]==docs and spec["positions"]==[i for i,x in part]
        tab=base.add(f,seq,z["panels"][n]["Direct"],rec)
        out[n]=inspect(tab,names)
    return out,dict(gpu=proof["gpu"],cpu=proof["cpu"],steps=z["steps"],seconds=z["seconds"],train=z["train"],
        cost=cost,mixed=sum(policy),policy=hx(policy),adapter=sha(folder/"adapter.safetensors"))
def main(tag,mm,aa="Same,Different,Mix",ss="107301"):
    models,arms,seeds=[v.split(",") for v in (mm,aa,ss)]
    assert all(len(v)==len(set(v))>0 for v in (models,arms,seeds))
    assert {"Same","Different"}<=set(arms) and set(arms)<=set(t.ARMS)
    f,data,sig=t.context(models[0],seeds[0],arms[0]);part=t.mention.units(f)
    groups=[x["key"] for i,x in part]
    src={**b.pins(),**c.pins([HERE,t.HERE,t.DOC,t.rare.HERE,t.rare.DOC,t.mention.HERE,t.mention.DOC,
        t.train.HERE,t.train.DOC,t.stem.HERE,t.stem.DOC,language.HERE,base.HERE,st.RESULTS/"1092/primary.json",st.RESULTS/"1092/raw.json"])}
    audits={};bins={n:{} for n in t.PANEL};fits=[]
    for m in models:
        for s in seeds:
            fits.append([m,s]);same={};checks={}
            tables={n:{} for n in t.PANEL}
            for a in arms:
                values,checks[a]=audit(m,s,a,src,f,data,part,same)
                for n in t.PANEL:tables[n][a]=values[n]
            for n,tab in tables.items():
                tab["Mean"]={k:(v+tab["Different"][k])/2 for k,v in tab["Same"].items()}
                pairs=[("Same","Different")]+[(a,k) for a in arms if a not in ("Same","Different") for k in ("Mean","Same","Different")]
                if {"Soft","Mix"}<=set(arms):pairs.append(("Soft","Mix"))
                for x,y in pairs:tab[x+"-"+y]={k:v-tab[y][k] for k,v in tab[x].items()}
                for name,v in tab.items():bins[n].setdefault(name,[]).append(v)
                print(m,s,n,[(a,round(100*tab[a]["cue"].mean(),2)) for a in arms],flush=True)
            audits[m+"_"+s]=dict(fixed=same,arms=checks)
    report={n:{a:p.batch(groups,np.ones(40,bool),p.combine(items),seed=11002026) for a,items in row.items()} for n,row in bins.items()}
    st.export(st.RESULTS/"1100"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],fits=fits,groups=groups,
        pins=src,arms=arms,report=report,audits=audits))
if __name__=="__main__":main(*sys.argv[1:])

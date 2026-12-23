"""Matched continuation training and changes from the original starting policies in each arm."""
from pathlib import Path
import os,sys,sqlite3
import numpy as np
import origin1114 as f
from origin1114 import t,c,q,geo,hx,sha,read,ROOT,l
import report1106 as ref
from report1106 import b,other,st
HERE=Path(__file__).resolve()
def record(study,m,s,a,src):
    body=b.geo.load(study,m,s,a,src)
    cert=read(c.dest(study,m,s,a)/"checked.json")
    folder=c.folder(study,m,s,a,cert["gpu"]);file=folder/"sealed.json";seal=read(file)
    assert sha(file)==cert["sealed"] and seal["job"]==cert["gpu"]
    assert seal["sig"]["arm"]==a
    if study==1066:assert body["design"]==seal["design"]
    else:assert body["steps"]==seal["steps"]
    src.update(seal["hashes"]);src.update(seal["sig"]["files"])
    src.update(c.pins([file]))
    features=other.features(body)
    assert features.pop("single").shape==(100,)
    assert all(v.shape==(200,) for v in features.values())
    return features,body,seal,dict(study=study,arm=a,steps=seal["steps"],gpu=cert["gpu"],cpu=cert["cpu"])
def learner(m,origins,src):
    s="106601"
    z,data,w,sig,texts=t.setup(m,s,"G_Min")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    fixed={};starts={};records={};steps={};scores={}
    for o in origins:
        _,_,folder,_,pins=geo.history(m,s,o)
        src.update(pins)
        v,before,base,rec=record(1066,m,s,o,src)
        prior=geo.maps.training(tk,data[0],s,o)
        assert base["steps"]==hx(prior) and l.summarize(prior)==before["cost"]
        if prior:l.checkbill(base["bill"],prior)
        else:assert base["bill"]=={}
        scores[o]=v;records[o]=rec
        if o!="Cold":rec["adapter"]=sha(folder/"adapter.safetensors")
        for a in f.POLICIES:
            name=o+"_"+a
            st0,arm=ref.source("G",a) if o=="Matched" else (1114,name)
            val,body,seal,details=record(st0,m,s,arm,src)
            rows,tests,meta=f.prep(tk,m,s,name.replace("Matched","Cold"),z,data,texts)
            assert meta["crossings"]==dict(Min=0,One=1,Coin=103)[a]
            assert all(sha(ROOT/path)==value for path,value in meta["reference"].items())
            src.update(meta["reference"])
            if o!="Matched":
                assert f.context(m,s,name)[3]==seal["sig"]
                assert body["details"]==meta
                assert seal["sig"]["initial"]==rec.get("adapter")
            else:
                assert seal["sig"]["initial"]==rec["adapter"]
            assert details["steps"]==hx(rows)==steps.setdefault(a,hx(rows))
            assert body["initial"]==seal["initial"]==starts.setdefault(o,seal["initial"])
            assert body["details"]==seal["details"]
            assert body["cost"]==l.summarize(rows)==fixed.setdefault("cost",body["cost"])
            l.checkbill(seal["bill"],rows)
            assert body["padded"]==seal["bill"]["padded"]==fixed.setdefault("padded",body["padded"])
            for key in ("n","hist","full_order","physical","targets","answers","tests","unique","literal"):
                assert fixed.setdefault(key,meta[key])==meta[key]
                if key!="literal":assert body["details"][key]==meta[key]
            details.update(assignment=meta["assign"],crossings=meta["crossings"],prompts=meta["observed_prompts"])
            records[name]=details;scores[name]=val
        for left,right in (("Coin","Min"),("One","Min"),("Coin","One"),("Min",""),("One",""),("Coin","")):
            x=o+"_"+left;y=o+"_"+right if right else o
            scores[x+"-"+y]={k:u-scores[y][k] for k,u in scores[x].items()}
        print(m,o,[(a,round(100*scores[o+a]["pixel_all"].mean(),2)) for a in ("","_Min","_One","_Coin")],flush=True)
    assert len(set(starts.values()))==len(starts) and len(set(steps.values()))==3
    for a in origins:
        if a=="Matched" or "Matched" not in origins:continue
        for b0 in ("Coin","One"):
            x=a+"_"+b0+"-"+a+"_Min";y="Matched_"+b0+"-Matched_Min"
            scores[x+"_relative"]={k:u-scores[y][k] for k,u in scores[x].items()}
    return scores,dict(fixed=fixed,starts=starts,steps=steps,records=records)
def main(tag,mm,oo="Cold,Matched,Mixed"):
    models=mm.split(",");origins=oo.split(",")
    assert len(set(models))==len(models)>0 and len(set(origins))==len(origins)>0
    assert set(origins)<={"Cold","Matched","Mixed"}
    src=c.pins([HERE,f.HERE,f.DOC,t.HERE,t.DOC,b.HERE,ref.HERE,other.HERE,Path(b.p.__file__),Path(st.__file__)])
    ids,_=b.source("G")
    checks={};out={}
    for m in models:
        vals,checks[m]=learner(m,origins,src)
        for key,tab in vals.items():out.setdefault(key,[]).append(tab)
    report={k:b.p.batch(ids,np.ones(len(ids),bool),b.p.combine(tab),seed=11142026) for k,tab in out.items()}
    st.export(c.P/"1114"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,students=models,origins=origins,
              checks=checks,report=report))
if __name__=="__main__":main(*sys.argv[1:])

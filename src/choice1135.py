"""Same-step singleton choices. Report finite distributions and paired conditional intervals."""
from itertools import combinations
import os,sys
from pathlib import Path
import numpy as np
import report1107 as r
from report1107 import c,st,maps,read,sha,ROOT,SEED
from report1066 import p
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1135_pre.md"
KEYS=("copy_X","pixel_all","pixel_X","other_pixel_X","pixel_M","valid")
RULES=("Shared","Self","Loss","X3","Oracle")
def digest(v):
    v=np.array(v)
    assert v.ndim==1 and 0<=v.min()<=v.max()<=100+1e-7
    return dict(n=len(v),mean=float(v.mean()),median=float(np.median(v)),
               p90=float(np.quantile(v,.9)),largest=float(v.max()),up10=int((v>=10-1e-7).sum()),
               fraction=float((v>=10-1e-7).mean()))
def comparisons(rows,raw,groups,same):
    detail=[]
    for step,g in sorted(groups.items()):
        for i,j in combinations(g,2):
            u,v=rows[i],rows[j]
            if same and u["case"]["edit"]!=v["case"]["edit"]:continue
            x,y=raw[i],raw[j]
            delta={k:round(abs(u["metrics"][k]-v["metrics"][k]),6) for k in KEYS}
            delta["regions"]=float(100*np.abs(x["pixel_all"]-y["pixel_all"]).mean())
            delta["switch"]=float(100*(x["right"]*y["wrong"]+y["right"]*x["wrong"]).mean())
            assert delta["regions"]+1e-7>=delta["pixel_all"]
            detail.append(dict(step=step,left=i,right=j,delta=delta))
    assert detail
    steps=sorted({v["step"] for v in detail})
    stats={}
    for key in detail[0]["delta"]:
        all_values=[pair["delta"][key] for pair in detail]
        means=[np.mean([pair["delta"][key] for pair in detail if pair["step"]==step]) for step in steps]
        stats[key]=dict(pair=digest(all_values),step=digest(means))
    return dict(n=len(detail),steps=len(steps),eligible=len({x[k] for x in detail for k in ("left","right")}),
                stats=stats,detail=detail)
def analyze(rows,raw,scores):
    groups={}
    for i,v in sorted(rows.items()):
        assert i==v["case"]["index"] and i!=107 and set(scores[i])==set(RULES[:-1])
        groups.setdefault(v["case"]["step"],[]).append(i)
    groups={step:g for step,g in groups.items() if len(g)>=2}
    pairs=comparisons(rows,raw,groups,False)
    same=comparisons(rows,raw,groups,True)
    selected={};vals={}
    for step,g in sorted(groups.items()):
        vals.setdefault("Uniform",[]).append({k:np.mean([raw[i][k] for i in g],axis=0) for k in KEYS})
        chosen={}
        for rule in RULES:
            def utility(i):
                return rows[i]["metrics"]["pixel_all"] if rule=="Oracle" else scores[i][rule]
            pick=min(g,key=lambda i:(-utility(i),i))
            chosen[rule]=pick
            vals.setdefault(rule,[]).append({k:raw[pick][k] for k in KEYS})
        selected[step]=dict(ids=g,chosen=chosen)
    results={key:p.combine(v) for key,v in vals.items()}
    levels={key:{k:a.mean(0)[None,:] for k,a in z.items()} for key,z in results.items()}
    for rule in RULES:
        levels[rule+"-Uniform"]={k:levels[rule][k]-levels["Uniform"][k] for k in KEYS}
    assert np.all(results["Oracle"]["pixel_all"].mean(1)+1e-12>=results["Uniform"]["pixel_all"].mean(1))
    assert all(v["pixel_all"].shape==(1,200) for v in levels.values())
    report={key:p.batch(np.arange(200),np.ones(200,bool),z,seed=11352026) for key,z in levels.items()}
    return dict(contrasts=pairs,same=same,selected=selected,report=report)
def main():
    sources={k:c.P/str(k)/file for k,file in ((1107,"granite.json"),(1108,"all.json"),(1110,"all.json"))}
    pins=c.pins([HERE,DOC,r.HERE,Path(maps.__file__),Path(p.__file__),Path(st.__file__),*sources.values()])
    z,a,b=[read(path) for path in sources.values()]
    assert z["mode"]=="census" and z["models"]==["gr8"] and z["predictions"]=="all"
    for source in (z,a,b):
        assert all(sha(ROOT/k)==v for k,v in source["pins"].items())
        pins.update(source["pins"])
    entries=z["results"]["gr8"]["records"]
    rows={v["case"]["index"]:v for v in entries}
    assert len(rows)==len(entries)==228 and 107 not in rows
    raw={}
    for j in range(1,39):
        arm="P%02d"%j
        body=st.check(1107,"gr8",SEED,arm,pins)
        cert=read(c.dest(1107,"gr8",SEED,arm)/"checked.json")
        for fit in body["fits"]:
            idx=fit["case"]["index"];u=rows[idx];panel=fit["panel"]
            assert idx not in raw and cert["gpu"]==u["job"]
            assert all(u[k]==fit[k] for k in ("steps","case","outputs","trained"))
            assert u["outputs"]==panel["outputs"] and r.metric(panel)==u["metrics"]
            feat=maps.features(panel,"Dual")
            raw[idx]={k:feat[k] for k in KEYS}
            for k,field in (("right","pixel"),("wrong","other_pixel")):
                raw[idx][k]=np.asarray(panel["grades"][field],float).reshape(200,2,4)[:,:,1:3]
            assert np.all(raw[idx]["right"]+raw[idx]["wrong"]<=1.)
    assert raw.keys()==rows.keys()
    margins={}
    for m,v in b["values"].items():
        margin=dict(zip(v["info"]["G"]["ids"],v["decisions"]["G"]["margin"],strict=True))
        assert set(margin)==set(rows)|{107}
        margins[m]=margin
    assert len(margins)==7
    coef=a["values"]["gr8"]["coef"]
    assert set(map(int,coef))==set(rows)
    scores={i:dict(Shared=float(np.mean([v[i] for v in margins.values()])),Self=margins["gr8"][i],
             Loss=coef[str(i)]["Loss"],X3=coef[str(i)]["X3"]) for i in rows}
    out=analyze(rows,raw,scores)
    old=z["results"]["gr8"]["forecast"]["pixel_all"]["within"]
    assert old["n"]==out["contrasts"]["n"]
    print(out["contrasts"]["n"],out["same"]["n"],list(out["report"]),flush=True)
    st.export(c.P/"1135"/"granite.json",dict(job=os.environ["SLURM_JOB_ID"],pins=pins,
              census=z["job"],scores=scores,**out))
def test():
    rows={};raw={};scores={}
    for i in range(7):
        a=np.ones(200)*float(i in [0,1,5])
        rows[i]=dict(case=dict(step=(0,0,0,1,1,1,2)[i],index=i,edit=i%2),metrics={k:float(100*a.mean()) for k in KEYS})
        raw[i]={k:a for k in KEYS};raw[i].update(right=a,wrong=1-a)
        scores[i]=dict(Shared=0,Self=i,Loss=-i,X3=int(a.mean()))
    x=analyze(rows,raw,scores)
    assert x["same"]["n"]==2 and x["contrasts"]["n"]==6 and x["contrasts"]["steps"]==2
    assert x["contrasts"]["stats"]["regions"]["pair"]["up10"]==4
    assert x["selected"][1]["chosen"]==dict(Shared=3,Self=5,Loss=3,X3=5,Oracle=5)
    assert x["report"]["X3-Uniform"]["levels"]["pixel_all"]["mean"]==50.
    print("1135 passed")
if __name__=="__main__":{"main":main,"test":test}[sys.argv[1]]()

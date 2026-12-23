"""Audit likelihood selections, including training histories shared with existing arms."""
import os,sys,sqlite3
from pathlib import Path
import numpy as np
import select1111 as h
import report1106 as p
from report1106 import t,c,st,b,sha,ROOT,q,read,hx,rule,l
HERE=Path(__file__).resolve()
def new(m,s,k,a,z,u,texts,sc,src,fixed,data):
    arm=k+"_"+a
    rows,meta=h.direct(u,z,texts,s,arm,sc)
    if meta["identities"]:
        original=meta["identities"][0]
        val,details=p.obtain(k,m,original,s,u,z,texts,src,fixed,data)
        assert details["steps"]==hx(rows) and details["prompts"]==meta["observed_prompts"]
        assert details["crossings"]==meta["crossings"]
        return val,dict(**details,shared=original)
    if k=="G":body=b.geo.load(1111,m,s,arm,src)
    else:body=st.check(1111,m,s,arm,src)
    ck=read(c.dest(1111,m,s,arm)/"checked.json")
    folder=c.folder(1111,m,s,arm,ck["gpu"])
    label=folder/"sealed.json";seal=read(label)
    assert sha(label)==ck["sealed"] and seal["sig"]==h.setup(m,s,arm)[3]
    assert seal["hashes"]==t.f.assets(folder) and seal["job"]==ck["gpu"]
    src.update(c.pins([label]));src.update(seal["hashes"]);src.update(seal["sig"]["files"])
    assert (body["model"],body["seed"],body["arm"])==(m,s,arm)
    assert body["steps"]==seal["steps"]==hx(rows) and body["details"]==seal["details"]
    assert all(body["details"][key]==v for key,v in meta.items())
    assert body["cost"]==l.summarize(rows) and body["padded"]==seal["bill"]["padded"]
    assert sc["initial"][k]==body["initial"]==seal["initial"]
    for key in ("literal","n","full_order","hist","targets","answers","unique","physical"):
        assert fixed[key]==meta[key]
    for key in ("cost","padded","initial"):assert fixed[key]==body[key]
    assert fixed["tests"]==body["details"]["tests"]
    val=b.observations(k,data,body,None)
    if k=="G":
        ex=p.other.features(body)
        for key in ("pixel_AA","pixel_AB","pixel_BA","pixel_BB","copy_AB","copy_BA","other_pixel_AB","other_pixel_BA"):
            val[key]=ex[key]
    return val,dict(archive=1111,arm=arm,gpu=ck["gpu"],cpu=ck["cpu"],seconds=body["seconds"],train=body["train"],
           assignment=meta["assign"],prompts=meta["observed_prompts"],crossings=meta["crossings"],
           steps=body["steps"],adapter=sha(folder/"adapter.safetensors"),shared=None)
def main(tag,k,mm,lock,aa="Coin,High,Low,Min,Max"):
    path=c.P/"1110"/(lock+".json")
    saved=read(path)
    assert all(sha(ROOT/r)==v for r,v in saved["pins"].items())
    src=c.pins([HERE,h.HERE,h.DOC,h.r.HERE,h.r.DOC,p.HERE,b.HERE,path,Path(b.p.__file__),Path(st.__file__)])
    src.update(saved["pins"])
    s=rule.SEEDS[rule.DOMAIN[k]]
    groups,data=b.source(k);models=mm.split(",");pol=aa.split(",")
    assert pol[0]=="Coin" and len(set(pol))==len(pol) and len(set(models))==len(models)
    audit={};scores={};out={}
    for m in models:
        z,pack,w,sig,texts,sc=h.setup(m,s,k+"_High")
        assert sc==saved["values"][m]
        src.update(sig["files"])
        u,_,_=t.bank(q.r.CachedSize(c.get_tokenizer(m)),z,s,pack)
        fixed={};val={};arms={}
        for a in pol:
            if a in ("Low","High"):val[a],arms[a]=new(m,s,k,a,z,u,texts,sc,src,fixed,data)
            else:val[a],arms[a]=p.obtain(k,m,a,s,u,z,texts,src,fixed,data)
        for a in pol:
            for d in pol:
                if arms[a]["steps"]==arms[d]["steps"]:
                    assert arms[a]["gpu"]==arms[d]["gpu"]
        assert fixed["initial"]==sc["initial"][k] and fixed["literal"]==sc["info"][k]["literal"]
        scores[m]=sc["decisions"][k]
        audit[m]=dict(fixed=fixed,arms=arms)
        print(m,[(a,arms[a]["crossings"],round(100*val[a]["primary"].mean(),3)) for a in pol],flush=True)
        for x,y in (("High","Coin"),("Coin","High"),("High","Low"),("Low","Coin"),("High","Min"),("Low","Max"),
                    ("Min","Coin"),("Max","Coin")):
            if x in pol and y in pol:val[x+"-"+y]={key:u0-val[y][key] for key,u0 in val[x].items()}
        for key,v in val.items():out.setdefault(key,[]).append(v)
    reports={key:b.p.batch(groups,np.ones(len(groups),bool),b.p.combine(tab),seed=11112026) for key,tab in out.items()}
    st.export(c.P/"1111"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,domain=k,teacher=t.SOURCE,
         students=models,arms=pol,checks=audit,scores=scores,report=reports))
if __name__=="__main__":main(*sys.argv[1:])

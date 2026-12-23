"""Reconstruct every student history using one pre-existing verified collector, then compare executions."""
from pathlib import Path
import sys,os,sqlite3
import numpy as np
import single1106 as t
from single1106 import c,st,sha,ROOT,f,q,l,read,hx,rule
import report1094 as b
import report1101 as other
HERE=Path(__file__).resolve()
def source(k,policy):
    if policy=="Coin":return rule.DOMAIN[k],k+"_ms24"
    if policy=="Imitate" or k=="G" and policy=="Min":return rule.DOMAIN[k],k+"_olmo7"
    return 1106,k+"_"+policy
def obtain(k,m,policy,s,units,z,texts,src,fixed,modeldata):
    study,a=source(k,policy)
    if k=="G":body=b.geo.load(study,m,s,a,src)
    else:body=st.check(study,m,s,a,src)
    ck=read(c.dest(study,m,s,a)/"checked.json")
    d=c.folder(study,m,s,a,ck["gpu"])
    label=d/"sealed.json";seal=read(label);meta=body["details"]
    assert sha(label)==ck["sealed"] and seal["sig"]["arm"]==a
    assert (body["model"],body["seed"],body["arm"])==(m,s,a)
    assert seal["job"]==ck["gpu"] and seal["sig"]["job_lock"]==z["job"]
    assert f.assets(d)==seal["hashes"]
    assert all(seal["sig"]["files"][str(h.relative_to(ROOT))]==sha(h) for h in
        [f.HERE,rule.HERE,f.mat.HERE]+([t.HERE,t.DOC] if study==1106 else []))
    src.update(c.pins([label]));src.update(seal["hashes"])
    rows,recovered=t.direct(units,z,texts,s,policy)
    assert hx(rows)==body["steps"]==seal["steps"]
    assert meta==seal["details"] and seal["initial"]==body["initial"] and body["padded"]==seal["bill"]["padded"]
    assert body["cost"]==l.summarize(rows)
    assert all(meta[key]==value for key,value in recovered.items() if key in meta)
    assert recovered["failed"]==0
    for key in ("literal","n","full_order","hist","targets","answers","unique","physical"):
        assert fixed.setdefault(key,recovered[key])==recovered[key]
    for key in ("cost","padded","initial"):
        assert fixed.setdefault(key,body[key])==body[key]
    assert fixed.setdefault("tests",meta["tests"])==meta["tests"]
    val=b.observations(k,modeldata,body,None)
    if k=="G":
        extras=other.features(body)
        for key in ("pixel_AA","pixel_AB","pixel_BA","pixel_BB","copy_AB","copy_BA","other_pixel_AB","other_pixel_BA"):
            val[key]=extras[key]
    return val,dict(archive=study,arm=a,gpu=ck["gpu"],cpu=ck["cpu"],seconds=body["seconds"],train=body["train"],
           assignment=recovered["assign"],prompts=recovered["observed_prompts"],crossings=recovered["crossings"],
           steps=body["steps"],adapter=sha(d/"adapter.safetensors"))
def main(tag,k,mm,aa):
    proof=st.RESULTS/"1106/locked.json"
    obj=read(proof)
    assert all(sha(ROOT/f0)==v for f0,v in obj["pins"].items())
    assert obj["domains"][k]["edges"][t.SOURCE]["olmo7"]["all_literal"]
    src=c.pins([HERE,proof,t.HERE,t.DOC,other.HERE,b.HERE,f.HERE,rule.HERE,f.mat.HERE,Path(st.__file__),Path(b.p.__file__)])
    src.update(obj["pins"])
    models=mm.split(",");policies=aa.split(",");study=rule.DOMAIN[k]
    groups,modeldata=b.source(k);s=rule.SEEDS[study]
    counts={};audit={};out={}
    for m in models:
        z,data,wt,sig,texts=t.setup(m,s,k+"_Min")
        tk=q.r.CachedSize(c.get_tokenizer(m))
        units,_,_=t.bank(tk,z,s,data)
        fixed={};vals={};arms={}
        for pol in policies:
            vals[pol],u=obtain(k,m,pol,s,units,z,texts,src,fixed,modeldata)
            arms[pol]=u
            spec=obj["domains"][k]["policies"][pol]
            assert spec["observed_prompts"]==u["prompts"] and fixed["literal"]==spec["literal"]
            assert counts.setdefault(pol,u["crossings"])==u["crossings"]
        audit[m]=dict(fixed=fixed,arms=arms)
        print(m,[(pol,round(100*q0["primary"].mean(),3)) for pol,q0 in vals.items()],flush=True)
        for x,y in (("Min","One"),("One","Min"),("Min","Coin"),("Coin","Min"),("Min","Max"),("Max","Coin"),
                    ("Imitate","Coin"),("Min","Imitate"),("One","Coin")):
            if x in vals and y in vals:
                vals[x+"-"+y]={key:u-vals[y][key] for key,u in vals[x].items()}
        for key,v0 in vals.items():out.setdefault(key,[]).append(v0)
    reports={key:b.p.batch(groups,np.ones(len(groups),bool),b.p.combine(tab),seed=11062026) for key,tab in out.items()}
    st.export(st.RESULTS/"1106"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,domain=k,teacher=t.SOURCE,
           students=models,arms=policies,crossings=counts,checks=audit,report=reports))
if __name__=="__main__":main(*sys.argv[1:])

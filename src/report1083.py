"""Compare admission before replay. Certify any reused 1080 fit by its entire optimizer input."""
from pathlib import Path
import os,sys,sqlite3
import numpy as np
import approval1083 as task
import report1072 as b
import report1078 as intro
from report1072 import c,d,w,read,st,hx
HERE=Path(__file__).resolve()
def verify(m,s,a,protocol,src):
    rule,kind=task.split(a)
    plan=protocol["arms"][a]
    info=plan["details"]
    if info["same"]:
        assert rule=="Change" and info["gate"]["original"]==plan["steps"]
        study,name,worker=1080,kind,task.prior
    else:
        study,name,worker=1083,a,task
    z=b.load(study,m,s,name,src,worker)
    proof=read(c.dest(study,m,s,name)/"checked.json")
    f=c.folder(study,m,s,name,proof["gpu"])
    seal=read(f/"sealed.json")
    assert plan["steps"]==seal["steps"] and plan["cost"]==z["cost"]
    assert z["details"]==seal["details"]
    assert z["details"]=={k:v for k,v in info.items() if study==1083 or k not in ("gate","same")}
    gate=info["gate"]
    assert gate["rule"]==rule and gate["ids"]==gate["accepts"][rule]
    assert info["entries"]==z["cost"]["mass"]==z["cost"]["n"]/2
    assert z["cost"]["nonzero"]==info["entries"]*(2 if kind=="Split" else 1)
    return z,dict(study=study,action=name,plan=plan,gpu=proof["gpu"],padded=z["padded"])
def main(tag,mm,aa,seed="107301"):
    models=mm.split(",");arms=aa.split(",")
    assert all(t and len(t)==len(set(t)) for t in (arms,models))
    src={**b.pins(),**c.pins([HERE,task.HERE,task.DOC,task.BASE,intro.task.HERE,intro.task.DOC,
                             task.prior.HERE,task.prior.DOC,task.old.HERE,task.old.DOC,intro.HERE])}
    xs=d.checked()["groups"]["test"];fits=[];hist={};bins={}
    for m in models:
        path=st.RESULTS/"1083"/"inputs"/(m+"_"+seed+".json")
        protocol=read(path);src.update(c.pins([path]))
        assert protocol["model"]==m and protocol["seed"]==seed
        assert protocol["pins"]==task.context(m,seed,"Change_Replay")[-1]["files"]
        stock,f=intro.origin(m,src)
        entry=hist[m]={};fits.append([m,seed]);data={};same={}
        for a in arms:
            z,p=verify(m,seed,a,protocol,src);entry[a]=p;data[a]=z
            rule,kind=task.split(a);info=p["plan"]["details"]
            n=info["entries"]
            assert n-info["gate"]["wrong"]+info["gate"]["lost"]==sum(stock["panels"]["practice"]["Direct"]["grades"]["approved"])
            if rule in ("Change","Sample"):assert same.setdefault("n",n)==n
            for v in ("order","targets","physical","stats","source","expanded","entries","evaluation"):
                assert same.setdefault((rule,v),info[v])==info[v]
            if kind!="Split":assert same.setdefault((rule,"active"),info["active"])==info["active"]
            assert same.setdefault((rule,"padded"),p["padded"])==p["padded"]
        for mode in {task.split(a)[1] for a in arms}:
            data["Exact_"+mode]=b.load(1080,m,seed,mode,src,task.prior)
        pairs=[("Change_"+k,r+"_"+k) for k in task.ARMS for r in ("Valid","Sample","Exact")]
        pairs+=[(r+"_Split",r+"_Replay") for r in (*task.RULES,"Exact")]
        pairs+=[("Change_Half","Change_Replay"),("Valid_Split","Sample_Split"),("Sample_Replay","Valid_Replay")]
        for name in ("test","word"):
            tabs={a:z["panels"][name]["Direct"] for a,z in data.items()}
            obs=b.rows(xs,tabs,[(a,b) for a,b in pairs if a in tabs and b in tabs])
            for a,v in obs.items():bins.setdefault(name,{}).setdefault(a,[]).append(v)
        print(m,{a:p["study"] for a,p in entry.items()},flush=True)
    report={name:b.bootstrap(xs,v) for name,v in bins.items()}
    st.export(st.RESULTS/"1083"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,
                fits=fits,rules=arms,bills=hist,report=report))
if __name__=="__main__":main(*sys.argv[1:])

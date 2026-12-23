"""Compute paired changes for position clauses, separating semantic from word order agreement."""
from pathlib import Path
import sys,os,sqlite3
import numpy as np
import language1115 as f
from language1115 import S,ROOT,sha,hx,read,c
import report1066 as b
from report1066 import st,p
HERE=Path(__file__).resolve()
def record(m,a,src,fixed):
    study,method=f.ARMS[a]
    prior=b.load(study,m,S,method,src)
    body=st.check(1115,m,S,a,src)
    pr=read(c.dest(1115,m,S,a)/"checked.json")
    d=c.folder(1115,m,S,a,pr["gpu"])
    file=d/"sealed.json";seal=read(file)
    task,ref,path,sig=f.context(m,S,a)
    assert pr["sealed"]==sha(file) and seal["sig"]==sig and seal["hashes"]==f.base.assets(d)
    assert pr["gpu"]==seal["job"] and pr["registration"]==c.pins([f.receipt.HERE,f.receipt.DOC])
    log=d/("executed_"+pr["cpu"]+".json")
    assert pr["executed"]==body["executed"]==c.pins([log]) and body["details"]==seal["design"]
    src.update(c.pins([file,log]));src.update(seal["hashes"]);src.update(pr["registration"]);src.update(sig["files"])
    old=read(path/"generations.json")["Dual"];new=read(d/"predictions.json")
    positions=read(d/"pointers.json");spec=body["details"]
    assert hx(old)==spec["old"] and hx(positions)==spec["positions"] and len(new)==spec["n"]==12800
    for k,v in spec.items():
        if k!="old":assert fixed.setdefault(k,v)==v
    panels=body["panels"];receipts=read(log)
    assert set(panels)==set(positions) and panels["Full_Dual"]==prior["panels"]["Dual"]
    assert len(receipts)==body["calls"] and set(receipts)=={q for t in panels.values() for q in t["transactions"] if q}
    assert sorted([i for ptr in positions.values() for i in ptr])==list(range(14400))
    raw=old+new
    for k,t in panels.items():
        assert t["outputs"]==hx([raw[i] for i in positions[k]])
        assert t["out"]==sum(len(raw[i]) for i in positions[k])
        assert len(t["transactions"])==1600
        for i,v in enumerate(t["transactions"]):
            assert t["grades"]["valid"][i//8][i%8]==bool(v)
            assert t["grades"]["nonempty"][i//8][i%8]==bool(v and receipts[v]["foreground"])
    return panels,dict(gpu=pr["gpu"],cpu=pr["cpu"],parent=sig["origin"],n=body["calls"],
          seconds=body["seconds"],generation=body["generation"],tokens=sum(v["out"] for v in panels.values()))

def metrics(panels):
    d0=b.features(panels["Full_Dual"],"Dual")
    fields=("pixel","pixel_all","pixel_X","pixel_M","valid","copy","copy_X","wrong_nonempty","wrong_geo","geo","other_pixel","other_pixel_X","other_pixel_M")
    out={"Full_"+key:d0[key] for key in fields}
    for role in f.ROLES:
        u=[b.features(panels[role+order+"_Dual"],"Dual") for order in f.ORDERS]
        assert f.ORDERS==("FF","FR","RF","RR")
        pairs={}
        for key in fields:
            x=np.stack([z[key] for z in u])
            assert x.shape==(4,200)
            same=x[[0,3]].mean(0);diff=x[[1,2]].mean(0)
            pairs[key]=(same,diff)
            for j,o in enumerate(f.ORDERS):
                if key in ("pixel","pixel_all","other_pixel"):out[role+"_"+o+"_"+key]=x[j]
            for lbl,v in (("same",same),("diff",diff),("delta",diff-same),("mean",x.mean(0))):
                out[role+"_"+lbl+"_"+key]=v
            if key=="pixel_all":out[role+"_joint"]=x.min(0)
        for label,right,wrong in (("location","geo","wrong_geo"),("image","pixel","other_pixel")):
            for name,i,j in (("mention",0,1),("opposite",1,0)):
                out[role+"_"+label+"_"+name]=(pairs[right][i]+pairs[wrong][j])/2
        out[role+"_change"]=out[role+"_mean_pixel_all"]-out["Full_pixel_all"]
        out[role+"_excess"]=out[role+"_delta_other_pixel"]
        out[role+"_drop"]= -out[role+"_delta_pixel"]
    out["gap"]=out["Text_excess"]-out["Named_excess"]
    return out
def main(tag,mm,aa="Before,Min,Coin"):
    models=mm.split(",");arms=aa.split(",")
    assert len(models)==len(set(models)) and len(arms)==len(set(arms))
    task,_=f.d.checked()
    region=[x["key"] for x in task["Dual"]]
    src=c.pins([HERE,f.HERE,f.DOC,f.REFERENCE,Path(st.__file__),Path(b.__file__),Path(p.__file__)])
    out={};records={}
    for m in models:
        vals={};info={};fixed={}
        for a in arms:
            panels,info[a]=record(m,a,src,fixed)
            vals[a]=metrics(panels)
            print(m,a,[(name,round(vals[a][name].mean()*100,2)) for name in ("Full_pixel_all","Text_excess","Named_excess","gap")],flush=True)
        records[m]=dict(fixed=fixed,arms=info)
        for x,y in (("Coin","Before"),("Min","Before"),("Coin","Min"),("One","Min"),("Coin","One")):
            if x in arms and y in arms:vals[x+"-"+y]={k:v-vals[y][k] for k,v in vals[x].items()}
        for name,d0 in vals.items():out.setdefault(name,[]).append(d0)
    reports={key:p.batch(region,np.ones(200,bool),p.combine(tabs),seed=11152026) for key,tabs in out.items()}
    st.export(c.P/"1115"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,students=models,arms=arms,checks=records,report=reports))
if __name__=="__main__":main(*sys.argv[1:])

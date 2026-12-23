"""Audit complete-log selection, including the unchanged physical training set and the Full comparison."""
import os,sys,sqlite3
from pathlib import Path
from collections import Counter
import numpy as np
import singles1113 as h
from singles1113 import score,t,c,q,l,full,ROOT,hx,read,sha,rule
from report1106 import st,b,other
HERE=Path(__file__).resolve()

def inputs(rows):
    return [Counter(x for _,p,y,w in step if w for x in p) for step in rows]

def compare(a,b0):
    va,vb=map(lambda a0:sum(a0,Counter()),(a,b0))
    total=sum(va.values())+sum(vb.values())
    diff=lambda u,v:sum((u-v).values())+sum((v-u).values())
    return dict(changed_steps=sum(x!=y for x,y in zip(a,b0,strict=True)),
                l1=diff(va,vb),steps_l1=sum(diff(x,y) for x,y in zip(a,b0,strict=True)),
                total=total)

def audit(k,m,s,pol,z,texts,packed,sc,src,fixed,modeldata,sig):
    if pol=="Full":
        study=1099;a=k+"_"+t.SOURCE+"_Full"
        rows,_,meta=full.setup(z,a,packed)
        chosen=z["masks"][t.SOURCE]
        weights=[chosen[i] for i in packed[0]]
        expected=full.context(m,s,a)[3]
        assert meta["agreement"]==meta["agree_before"] and meta["source"]==hx(weights)
        assert meta["original"]==sc["info"][k]["stats"][1]
    else:
        study=1113;a=k+"_"+pol
        rows,_,meta=h.frompack(z,texts,packed,a,sc)
        weights=sc["decisions"][k][pol]["weights"]
        expected=dict(sig,arm=a)
        for name in ("targets","mass","literal","canonical","covered","cost"):
            assert fixed.setdefault(name,meta[name])==meta[name]
    assert meta["assignment"]==hx(weights)
    for n in ("physical","answers","n","unique","full_order","tests","skipped"):
        assert fixed.setdefault(n,meta[n])==meta[n]
    body=b.geo.load(study,m,s,a,src) if k=="G" else st.check(study,m,s,a,src)
    cert=read(c.dest(study,m,s,a)/"checked.json")
    d=c.folder(study,m,s,a,cert["gpu"]);label=d/"sealed.json";seal=read(label)
    assert sha(label)==cert["sealed"] and seal["job"]==cert["gpu"]
    assert full.assets(d)==seal["hashes"] and seal["sig"]==expected
    assert seal["initial"]==body["initial"]==sc["initial"][k]
    assert seal["details"]==body["details"]==meta and body["steps"]==seal["steps"]==hx(rows)
    assert (body["model"],body["seed"],body["arm"])==(m,s,a)
    l.checkbill(seal["bill"],rows)
    assert meta["cost"]==body["cost"]==l.summarize(rows) and body["padded"]==seal["bill"]["padded"]
    assert fixed.setdefault("padded",body["padded"])==body["padded"]
    cells=np.array(weights,int).sum(0).tolist()
    assert sum(cells)==meta["cost"]["nonzero"]==meta["cost"]["mass"]
    assert cells[0]+cells[3]==meta["agreement" if pol=="Full" else "agree"]
    src.update(c.pins([label]));src.update(seal["hashes"]);src.update(expected["files"])
    val=b.observations(k,modeldata,body,None)
    if k=="G":
        extra=other.features(body)
        for name in ("pixel_AA","pixel_AB","pixel_BA","pixel_BB","copy_AB","copy_BA","other_pixel_AB","other_pixel_BA"):
            val[name]=extra[name]
    active=inputs(rows)
    return val,dict(archive=study,arm=a,gpu=cert["gpu"],cpu=cert["cpu"],seconds=body["seconds"],train=body["train"],
        assignment=meta["assignment"],cells=cells,first=cells[0]+cells[2],agree=cells[0]+cells[3],n=sum(cells),
        active_tokens=sum(sum(c0.values()) for c0 in active),hist=meta["hist"],steps=body["steps"],
        adapter=sha(d/"adapter.safetensors")),active

def main(tag,k,mm,lock):
    file=c.P/"1112"/(lock+".json");saved=read(file)
    assert all(sha(ROOT/path)==v for path,v in saved["pins"].items())
    src=c.pins([file,HERE,score.HERE,score.DOC,h.HERE,h.DOC,full.HERE,full.DOC,b.HERE,other.HERE,Path(st.__file__),Path(b.p.__file__)])
    src.update(saved["pins"])
    s=rule.SEEDS[rule.DOMAIN[k]]
    ids,modeldata=b.source(k);models=mm.split(",")
    assert models and len(set(models))==len(models)
    pol=["High","Random","Low","Full"]
    histories={};out={}
    for m in models:
        z,data,w,sig,texts,sc=h.setup(m,s,k+"_High")
        assert sc==saved["values"][m]
        packed=full.units(q.r.CachedSize(c.get_tokenizer(m)),z,s,data)
        fixed={};vals={};arms={};active={};delta={}
        for a in pol:
            vals[a],arms[a],active[a]=audit(k,m,s,a,z,texts,packed,sc,src,fixed,modeldata,sig)
        assert len({u["assignment"] for u in arms.values()})==4
        for x,y in (("Random","High"),("Low","High"),("Low","Random"),("Full","High"),("Full","Random"),("Full","Low")):
            key=x+"-"+y
            vals[key]={name:v-vals[y][name] for name,v in vals[x].items()}
            delta[key]=compare(active[x],active[y])
            assert (delta[key]["changed_steps"]==0)==(arms[x]["hist"]==arms[y]["hist"])
        for name,v in vals.items():out.setdefault(name,[]).append(v)
        histories[m]=dict(fixed=fixed,arms=arms,histogram=delta)
        print(m,k,[(a,arms[a]["agree"],round(100*vals[a]["primary"].mean(),2)) for a in pol],flush=True)
    reports={a:b.p.batch(ids,np.ones(len(ids),bool),b.p.combine(tab),seed=11132026) for a,tab in out.items()}
    st.export(c.P/"1113"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,domain=k,teacher=t.SOURCE,
         students=models,arms=pol,checks=histories,report=reports))
if __name__=="__main__":main(*sys.argv[1:])

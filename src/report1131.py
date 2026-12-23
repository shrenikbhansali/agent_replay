"""Paired effects of histories across three views of the same decimal river extents."""
from pathlib import Path
from collections import Counter
import sys,os,sqlite3
import numpy as np
import rivers1131 as f
import cxpanel as p
from cxpanel import st
from rivers1131 import ROOT,S,c,sha,hx,read,grid
HERE=Path(__file__).resolve()
def regions():
    z=read(grid.OUT);n=len(z["indices"])
    pairs=[{x[1],y[1]} for x,y in zip(z["indices"],z["partners"],strict=True)]
    assert len(pairs)==n==72
    owner=list(range(n))
    for i,a in enumerate(pairs):
        for j,b in enumerate(pairs[:i]):
            if a&b:
                g,h=owner[i],owner[j]
                owner=[h if q==g else q for q in owner]
    for i,a in enumerate(pairs):
        for j,b in enumerate(pairs[:i]):
            if a&b:assert owner[i]==owner[j]
    return owner
def metrics(summary):
    out={}
    for view in f.VIEWS:
        mat={k:np.asarray(t,float).reshape(72,2,4) for k,t in summary[view+"_Dual"]["grades"].items()}
        assert all(np.isin(t,[0,1]).all() for t in mat.values())
        g=mat.__getitem__;eq=np.array_equal
        assert eq(g("pixel")+g("parse_fail")+g("wrong_nonempty")+g("blank"),np.ones((72,2,4)))
        assert eq(g("weak"),g("weak_false")+g("exact")) and eq(g("display"),g("repair"))
        assert eq(g("wrong_visible"),g("other_pixel"))
        assert (g("exact")<=g("pixel")).all() and (g("geo")<=g("digits")).all()
        assert eq(g("copy")[:,:,[1,2]],g("wrong_geo")[:,:,[1,2]])
        tab={};out[view]=tab
        for k,a in mat.items():
            tab[k]=a.mean((1,2))
            tab[k+"_X"]=a[:,:,[1,2]].mean((1,2))
            tab[k+"_M"]=a[:,:,[0,3]].mean((1,2))
            tab[k+"_all"]=a.min((1,2))
    return out
def record(m,a,pins):
    task,ref,path,sig,meta=f.locked(m,S,a)
    u=st.check(1131,m,S,a,pins);pr=read(c.dest(1131,m,S,a)/"checked.json")
    out=c.folder(1131,m,S,a,pr["gpu"]);seal=read(out/"sealed.json")
    assert seal["job"]==pr["gpu"] and sha(out/"sealed.json")==pr["sealed"] and seal["sig"]==sig
    assert seal["hashes"]==f.base.assets(out) and seal["design"]==u["details"]==meta
    assert pr["registration"]==c.pins([f.receipt.HERE,f.receipt.DOC])
    assert u["executed"]==pr["executed"]==c.pins([out/("executed_"+pr["cpu"]+".json")])
    raw=read(out/"predictions.json");ptr=read(out/"pointers.json");receipts=read(out/("executed_"+pr["cpu"]+".json"))
    assert set(ptr)==set(u["panels"]) and len(ptr)==3 and len(receipts)==u["calls"] and hx(ptr)==meta["positions"]
    assert len(raw)==1728 and list(range(1728))==sorted(j for a0 in ptr.values() for j in a0)
    assert set(receipts)=={v for info in u["panels"].values() for v in info["transactions"] if v}
    for k,info in u["panels"].items():
        assert info["outputs"]==hx([raw[j] for j in ptr[k]])
        assert len(info["transactions"])==576
        for i,v in enumerate(info["transactions"]):
            assert bool(v)==info["grades"]["valid"][i//8][i%8]
            if v:
                img=receipts[v];assert img["parameters"]["LAYERS"]=="rivers"
                assert info["grades"]["nonempty"][i//8][i%8]==bool(img["foreground"])
    pins.update(sig["files"]);pins.update(seal["hashes"]);pins.update(u["executed"])
    pins.update(c.pins([out/"sealed.json"]))
    return metrics(u["panels"]),dict(gpu=pr["gpu"],cpu=pr["cpu"],parent=sig["origin"],
          adapter=sig["adapter"],n=u["calls"],seconds=u["seconds"],device=read(out/"environment.json")["device"])
def diff(a,b):
    assert a.keys()==b.keys()
    return {k:a[k]-b[k] for k in a}
def intervals(tables,group):
    flag=np.ones(72,bool)
    out={}
    for a,values in tables.items():
        out[a]={}
        for v,x in values.items():
            out[a][v]=p.batch(group,flag,x,seed=11312026)
    return out
def main(tag,mm):
    pins=c.pins([HERE,f.HERE,f.DOC,Path(p.__file__),Path(st.__file__)])
    ms=mm.split(",");assert len(set(ms))==len(ms)
    group=regions();checks={};hist={}
    for m in ms:
        v={};checks[m]={}
        for a in f.ARMS:
            v[a],checks[m][a]=record(m,a,pins)
        assert len({u["device"] for u in checks[m].values()})==1
        for a,b in (("Coin","Min"),("One","Min"),("Coin","One")):
            v[a+"-"+b]={k:diff(v[a][k],v[b][k]) for k in f.VIEWS}
        for a,views in v.items():
            for j in ("User","Both"):views[j+"-Layer"]=diff(views[j],views["Layer"])
            for k,t in views.items():hist.setdefault(a,{}).setdefault(k,[]).append(t)
        print(m,[(a,round(float(r["Layer"]["pixel_X"].mean()*100),2)) for a,r in v.items()],flush=True)
    stacked={a:{k:p.combine(rows) for k,rows in vals.items()} for a,vals in hist.items()}
    report=intervals(stacked,np.arange(72))
    secondary=intervals(stacked,group) if len(set(group))>=10 else None
    if secondary:
        for a in report:
            for key in report[a]:
                for k,x in report[a][key]["levels"].items():
                    assert x["mean"]==secondary[a][key]["levels"][k]["mean"]
    st.export(c.P/"1131"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=pins,students=ms,
        checks=checks,components=group,sizes=sorted(Counter(group).values(),reverse=True),report=report,feature=secondary))
if __name__=="__main__":main(*sys.argv[1:])

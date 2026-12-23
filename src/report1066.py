"""Audit WMS executions and quantify joint behavior over disjoint pairs of regions."""
from pathlib import Path
from collections import Counter
import os,sys,itertools,sqlite3
import numpy as np
import maps1066 as acq
import save1066 as persist
from maps1066 import d,c,server,ROOT,hx,read,sha
import cxpanel as p
from cxpanel import st
def load(study,m,s,a,src):
    z=st.check(study,m,s,a,src)
    assert (z["model"],z["seed"],z["arm"])==(m,s,a)
    proof=read(c.dest(study,m,s,a)/"checked.json")
    assert proof['registration']==c.pins([persist.HERE,persist.DOC])
    src.update(proof['registration'])
    folder=c.folder(study,m,s,a,proof["gpu"])
    path=folder/("executed_"+proof["cpu"]+".json")
    txt=folder/"sealed.json"
    assert proof["sealed"]==sha(txt) and proof["executed"]==z["executed"]==c.pins([path])
    seal=read(txt)
    assert seal["job"]==proof["gpu"] and seal["hashes"]==acq.assets(folder,a!="Cold")
    src.update(c.pins([path,txt,folder/"generations.json"]))
    raw=read(folder/"generations.json")
    assert all(tab["outputs"]==hx(raw[k]) for k,tab in z["panels"].items())
    receipts=read(path)
    assert len(receipts)==z["calls"] and set(receipts)=={t for tab in z["panels"].values() for t in tab["transactions"] if t}
    for tab in z["panels"].values():
        valid=np.asarray(tab["grades"]["valid"]).reshape(-1)
        nonempty=np.asarray(tab["grades"]["nonempty"]).reshape(-1)
        ary=tab["transactions"]
        assert len(valid)==len(ary)
        assert [bool(t) for t in ary]==valid.tolist()
        assert [bool(t and receipts[t]["foreground"]>0) for t in ary]==nonempty.tolist()
    return z
def evidence(table,kind="exact"):
    grades=table["grades"]
    bits=np.asarray(grades[kind],int)
    assert bits.shape==(256,4) and np.isin(bits,[0,1]).all()
    n=bits.sum(1);cross=bits[:,1]+bits[:,2]
    matching=bits[:,0]+bits[:,3]
    diag=(matching==2)&(cross==0)
    anti=(matching==0)&(cross==2)
    assert np.array_equal(matching+cross,n)
    a,b,c1,e=bits.T
    independent=((a+b)*(b+e)+(c1+e)*(a+c1))/np.maximum(1,n)
    total=int(n.sum());h=max(1,total)
    patt=dict(Counter("".join(map(str,row)) for row in bits))
    assert patt.get("1001",0)==diag.sum() and patt.get("0110",0)==anti.sum()
    return dict(approved=total,questions=int(sum(n>0)),failed=int(sum(n==0)),full=int(sum(n==4)),
         by_cell=bits.sum(0).tolist(),patterns=patt,match_only=int(diag.sum()),cross_only=int(anti.sum()),
         recorded=float(cross.sum()/h),independent=float(independent.sum()/h),
         false=int((bits*(1-np.asarray(grades["exact"]))).sum()),bits=hx(bits.tolist()))
def features(panel,k):
    world=2 if k in ("Alias","Dual") else 1
    n=len(panel["grades"]["exact"])
    assert n==(200 if world==2 else 100 if k=="Single" else 256)
    matrices={}
    for f,y in panel["grades"].items():
        x=np.asarray(y,float).reshape(n,world,4)
        assert np.isin(x,[0,1]).all()
        matrices[f]=x
    x=matrices
    assert np.array_equal(x["pixel"]+x["wrong_nonempty"]+x["blank"]+x["parse_fail"],np.ones_like(x["exact"]))
    assert np.array_equal(x["weak"],x["weak_false"]+x["exact"])
    assert np.array_equal(x["exact"],x["geo"]*x["display"])
    assert np.all(x["exact"]<=x["pixel"]) and np.array_equal(x["repair"],x["display"])
    assert np.all(x["wrong_visible"]<=x["wrong_nonempty"])
    assert np.all(x["wrong_visible"]==x["other_pixel"]) if world==2 else not x["wrong_visible"].any()
    groups=dict(M=[0,1],X=[2,3]) if k=="Alias" else dict(M=[0,3],X=[1,2])
    out={}
    for field,b in matrices.items():
        out[field]=b.mean((1,2))
        for g,js in groups.items():
            z=b[:,:,js]
            out[field+"_"+g]=z.mean((1,2))
            if field in ("exact","pixel","display","geo","valid","repair"):
                out[field+"_all"+g]=z.min((1,2))
        if field in ("pixel","geo","exact","display","valid","repair","wrong_geo"):
            out[field+"_all"]=b.min((1,2))
            for j,(cur,prev) in enumerate(d.cells(k)):
                out[field+"_"+"ABC"[cur]+"ABC"[prev]]=b[:,:,j].mean(1)
        if world==2 and k=="Dual" and field in ("geo","pixel","exact"):
            y=b.reshape(n,2,2,2)
            # Same previous bytes when both world and previous order are flipped.
            out[field+"_by_previous"]=np.minimum(y[:,0],y[:,1,:,::-1]).mean((1,2))
            out[field+"_by_current"]=y.min(2).mean((1,2))
            out[field+"_by_area"]=y.min(1).mean((1,2))
    if k!="Alias":
        for label,index in (("client_in",[0,0,3,3]),("client_out",[0,3,0,3])):
            # Reuse a matching-call exact prediction. Equivalent input or output translated by client.
            corr=x["exact"][:,:,index]
            out[label+"_all"]=corr.min((1,2));out[label+"_X"]=corr[:,:,[1,2]].mean((1,2))
            assert np.all(out[label+"_all"]==out["exact_allM"])
    return out
def combine(tables):
    out={k:features(t,k) for k,t in tables.items() if k in ("Dual","Single","Alias")}
    assert set(out)=={"Dual","Single","Alias"}
    a,b=out["Dual"],out["Alias"]
    for metric in ("pixel","exact","display","geo","repair","valid"):
        a[metric+"_all16"]=a[metric+"_all"]*b[metric+"_all"]
        a[metric+"_mean16"]=(a[metric]+b[metric])/2
    return out
def evaluate(tabs,bins,pairs):
    data={a:combine(z["panels"]) for a,z in tabs.items()}
    for a,b in pairs:
        assert a+"-"+b not in data
        delta={k:{f:v-data[b][k][f] for f,v in panel.items()} for k,panel in data[a].items()}
        for k in delta:
            for field in ("exact_all","pixel_all","geo_all","pixel_X","exact_X"):
                delta[k][field+"_vs_client"]=data[a][k][field]-data[b][k]["client_out_"+field.split("_")[1]] if k!="Alias" else data[a][k][field]-data[b]["Dual"]["client_out_"+field.split("_")[1]]
                comp="repair"+field[field.index("_"):]
                delta[k][field+"_vs_repair"]=data[a][k][field]-data[b][k][comp]
        data[a+"-"+b]=delta
    for a,panels in data.items():
        for k,feat in panels.items():bins.setdefault(a,{}).setdefault(k,[]).append(feat)
def summaries(task,bins):
    report={}
    for a,panels in bins.items():
        r=report[a]={}
        for k,series in panels.items():
            y=p.combine(series)
            xs=task["Dual" if k=="Alias" else k]
            ids=[x["key"] for x in xs]
            assert len(set(ids))==len(ids)
            mask=np.ones(len(ids),bool)
            r[k]=p.batch(ids,mask,y,seed=10662026)
            small={key:v for key,v in y.items() if key in ("pixel_all","pixel_X","pixel_M","display","geo","geo_all","pixel_all16","wrong_visible_X")}
            r[k+"_edits"]=p.bygroup([x["edit"] for x in xs],small)
    return report
def pins():
    return {**d.pins(),**c.pins([d.OUT,server.HERE,Path(acq.__file__),Path(p.__file__),Path(st.__file__),Path(__file__)])}
def main(tag,mm,ss,aa):
    models,seeds,arms=[x.split(",") for x in (mm,ss,aa)]
    assert all(t and len(t)==len(set(t)) for t in (models,seeds,arms))
    assert set(arms)<=set(acq.ARMS)
    task,ref=d.checked()
    src=pins();bills={};fits=[];bins={}
    pairs=[(a,b) for a,b in (("Mixed","Matched"),("Matched","Cold"),("Mixed","Cold")) if a in arms and b in arms]
    for m,s in itertools.product(models,seeds):
        tables={a:load(1066,m,s,a,src) for a in arms}
        fits.append([m,s]);bill=bills[m+"_"+s]={}
        for a,z in tables.items():
            assert z["design"]==tables[arms[0]]["design"]
            stats={k:evidence(z["panels"]["practice"],k) for k in ("exact","weak","nonempty","valid")}
            bill[a]=dict(stats=stats,**{k:z[k] for k in ("cost","seconds","train","peak","calls","design","padded")})
            print(m,s,a,stats["exact"]["by_cell"],stats["weak"]["false"],flush=True)
        evaluate(tables,bins,pairs)
    report=summaries(task,bins)
    st.export(st.RESULTS/"1066"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
           arms=arms,bills=bills,report=report))
if __name__=="__main__":main(*sys.argv[1:])

"""Paired evaluation on complete sets of eight ambiguous invocations, stratified by operation."""
from pathlib import Path
import os,sys,itertools,sqlite3,collections
import numpy as np
import stock1072 as w
from stock1072 import c,sha,read,hx,d,once,e
import cxpanel as p
from cxpanel import st
HERE=Path(__file__).resolve()
OPS=d.OPERATIONS
def pins():
    return {**d.pins(),**c.pins([HERE,w.HERE,w.DOC,d.OUT,once.HERE,Path(st.__file__),Path(p.__file__)])}
def load(study,m,s,a,src,worker=w):
    z=st.check(study,m,s,a,src)
    assert (z["model"],z["seed"],z["arm"])==(m,s,a)
    dest=c.dest(study,m,s,a);proof=read(dest/"checked.json")
    f=c.folder(study,m,s,a,proof["gpu"])
    seal=read(f/"sealed.json");path=f/("executed_"+proof["cpu"]+".json")
    assert seal["job"]==proof["gpu"] and proof["sealed"]==sha(f/"sealed.json")
    assert seal["hashes"]==worker.assets(f)
    assert proof["executed"]==z["executed"]==c.pins([path])
    src.update({**seal["hashes"],**c.pins([path,f/"sealed.json"])})
    raw=read(f/"generations.json")
    rs=read(path)
    assert z["calls"]==len(rs) and all(t==r["key"]==e.key(r["operation"],r["client"],r["parameters"]) for t,r in rs.items())
    used=set()
    for name,panel in z["panels"].items():
        if "Direct" in panel:
            assert panel["Direct"]["outputs"]==hx(raw[name])
        for k,tab in panel.items():
            keys=tab["transactions"];valid=tab["grades"]["valid"]
            used.update(t for t in keys if t)
            assert [int(bool(t)) for t in keys]==valid and len(valid)==len(tab["budget"])
            assert [int(bool(t and not rs[t]["nonempty"])) for t in keys]==tab["grades"]["empty"]
    assert used==set(rs)
    if study==1072:
        assert z["hidden"]==hx(raw["hide"]) and z["read_once"]==once.audit(z["choices"])
        assert z["design"]==seal["design"]
    return z
def logstats(seq,tab):
    y=tab["grades"]
    assert len(seq)==1024
    assert all(len(t)==1024 and set(t)<={0,1} for t in y.values())
    x=np.array([t[0]["op"] for t in seq]);k=np.array([2*t[3]+t[4] for t in seq])
    assert np.array_equal(x[::2],x[1::2])
    vals=np.asarray(y["approved"],int)
    assert np.array_equal(vals,np.array(y["success"])) and np.all(vals<=np.array(y["weak"]))
    result={}
    for name in ("all",*OPS[:2]):
        take=(x==name) if name!="all" else np.ones(len(seq),bool)
        agree=(k==0)|(k==3)
        attempts=[int(np.sum((k==j)&take)) for j in range(4)]
        passes=[int(np.sum(vals[(k==j)&take])) for j in range(4)]
        base=float(agree[take].mean())
        match=float(agree[take&(vals==1)].mean()) if sum(passes) else None
        pairs=vals[take].reshape(-1,2);copied=np.array(y["copy"])[take].reshape(-1,2)
        current=k[take].reshape(-1,2)//2
        assert np.all(np.sort(k[take].reshape(-1,2)%2,axis=1)==[0,1])
        both=pairs.min(1)
        both_same=(current[:,0]==current[:,1])
        eligible=(both==1)&(copied.min(1)==1)&~both_same
        assert int(eligible.sum())==int((pairs*agree[take].reshape(-1,2)).min(1).sum())
        counts={g:int(np.asarray(v)[take].sum()) for g,v in y.items()}
        result[name]=dict(attempts=attempts,passes=passes,total=sum(passes),matched=match,base=base,
            excess=match-base if match is not None else None,any=int(pairs.max(1).sum()),both=int(both.sum()),
            same_current=int(both[both_same].sum()),eligible=int(eligible.sum()),counts=counts,
            tokens=sum(np.array(tab["budget"],int)[take]).item())
    return result
def features(xs,tab):
    shape=(len(xs),2,4)
    g={k:np.array(t,dtype=float).reshape(shape) for k,t in tab["grades"].items()}
    assert all(np.isin(v,[0,1]).all() for v in g.values())
    assert np.array_equal(g["success"]+g["wrong"],g["valid"])
    assert np.array_equal(g["approved"]+g["equivalent"],g["success"])
    assert np.all(g["nonempty_wrong"]<=g["wrong"])
    assert np.array_equal(g["approved"],g["object"]*g["edit"])
    assert np.all(g["stale"]<=g["wrong"])
    assert not g["stale"][:,:,[0,3]].any()
    g.update(invalid=1-g["valid"],U1=g["success"]-g["wrong"],U2=g["success"]-2*g["wrong"],
             tokens=np.array(tab["budget"],float).reshape(shape)/100)
    out={}
    for k,v in g.items():
        out[k]=v.mean((1,2))
        if k in ("valid","success","approved","object","edit","copy","wrong","nonempty_wrong","tokens","U1","U2","invalid"):
            for label,j in (("X",[1,2]),("M",[0,3])):
                out[k+"_"+label]=v[:,:,j].mean((1,2))
        if k in ("success","approved","object","edit","valid"):
            out[k+"_all"]=v.min((1,2))
            out[k+"_allX"]=v[:,:,[1,2]].min((1,2))
            out[k+"_allM"]=v[:,:,[0,3]].min((1,2))
    out["stale_X"]=g["stale"][:,:,[1,2]].mean((1,2))
    out["copied_X"]=g["copied_call"][:,:,[1,2]].mean((1,2))
    # In these pairs only prior documentation changes, while the current instructions and raw call stay fixed.
    for field in ("success","object","approved"):
        v=g[field].reshape(len(xs),2,2,2)
        q=np.minimum(v[:,0,:,:],v[:,1,:,::-1])
        mask=np.array([[r in x["shared"] for r in (0,1)] for x in xs])
        assert np.all(mask.sum(1)==[1 if x["op"]=="Window" else 2 for x in xs])
        out[field+"_both_previous"]=(q*mask[:,None,:]).sum((1,2))/(2*mask.sum(1))
        out[field+"_both_current"]=v.min(2).mean((1,2))
    return out
def rows(xs,tables,pairs):
    out={k:features(xs,t) for k,t in tables.items()}
    for a,b in pairs:
        assert a!=b
        g=out[a+"-"+b]={k:v-out[b][k] for k,v in out[a].items()}
        left=out[a]["success_all"];right=out[b]["success_all"]
        g["won"]=left*(1-right);g["lost"]=right*(1-left)
    return out
def bootstrap(xs,bins):
    # Within every operation draw the same 100 region/interpretation pairs for all hypotheses.
    ops=np.array([r["op"] for r in xs]);keys=[x["key"] for x in xs]
    assert len(set(keys))==len(xs)==400 and all(sum(ops==op)==100 for op in OPS)
    rng=np.random.default_rng(10722026);reps=10000
    weights=np.empty((400,reps),float)
    for op in OPS:weights[ops==op]=rng.multinomial(100,np.full(100,.01),size=reps).T
    result={}
    for name,part in bins.items():
        stacked=p.combine(part);metrics=list(stacked)
        y=np.stack([stacked[k] for k in metrics])*100
        assert y.ndim==3 and y.shape[-1]==400 and np.isfinite(y).all()
        simple={}
        for op in OPS:
            keep=ops==op;A=y[:,:,keep]
            points=A.mean(2);value=points.mean(1)
            resampled=A.mean(1)@weights[keep]/100
            simple[op]=(points,value,resampled)
        doc=result[name]={}
        for group,choices in [(k,[k]) for k in OPS]+[("familiar",OPS[:2]),("held",OPS[2:]),("all",OPS)]:
            points,values,dist=[sum(simple[op][j] for op in choices)/len(choices) for j in range(3)]
            lo,hi=np.quantile(dist,[.025,.975],axis=1)
            levels={k:dict(mean=st.rounded(values[j]),lo=st.rounded(lo[j]),hi=st.rounded(hi[j]),
                   by_fit=st.rounded(points[j])) for j,k in enumerate(metrics)}
            doc[group]=dict(levels=levels,n=100*len(choices))
    return result
def comparisons(tables):
    out=[(a,"Direct") for a in tables if a!="Direct"]
    out+=[("Cycled","Once"),("OnceHide","Hide"),("KnownHide","OnceHide"),("KnownDirect","KnownHide")]
    return out
def main(tag,mm):
    models=mm.split(",");assert models and len(set(models))==len(models)
    src=pins();fits=[];bills={};bins={};practice={};fixture=d.checked()
    xs=fixture["groups"]["test"];seq=w.sequences(fixture)
    for m in models:
        z=load(1072,m,"107201","Cold",src)
        fits.append([m,"107201"])
        practice[m]=logstats(seq["practice"],z["panels"]["practice"]["Direct"])
        bills[m]={k:z[k] for k in ("design","read_once","seconds","record","timing","peak","calls")}
        for name in ("test","word"):
            tab=z["panels"][name]
            estimates=rows(xs,tab,comparisons(tab))
            assert estimates["Known"]["success_all"].min()==1 and estimates["Copy"]["success_all"].max()==0
            for a,q in estimates.items():bins.setdefault(name,{}).setdefault(a,[]).append(q)
        print(m,practice[m]["all"]["total"],practice[m]["all"]["eligible"],flush=True)
    report={name:bootstrap(xs,v) for name,v in bins.items()}
    delta=bootstrap(xs,{a:[{k:q[k]-t[k] for k in q} for q,t in zip(bins["word"][a],bins["test"][a])]
                 for a in ("Direct","Once","Cycled","Retry")})
    gaps=[x["all"]["excess"] for x in practice.values()]
    excess=100*sum(gaps)/len(gaps) if None not in gaps else None
    st.export(st.RESULTS/"1072"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,bills=bills,
                practice=practice,excess=excess,report=report,word_minus_test=delta))
if __name__=="__main__":main(*sys.argv[1:])

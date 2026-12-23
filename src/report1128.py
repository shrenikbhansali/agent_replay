"""Conditional transmission of teacher-specific errors through the credit on verified descriptions."""
import os,sys,sqlite3
from pathlib import Path
import numpy as np
import teacher1128 as f
from teacher1128 import c,l,q,d,read,sha,hx,st,SEED,ORDERS,TEACHERS,ROOT,origin,receipt
import report1115 as old
from report1115 import p,b
HERE=Path(__file__).resolve()
def matrices(panels):
    labels=["Named"+o+"_Dual" for o in ORDERS]
    z={k:np.stack([np.asarray(panels[label]["grades"][k],float).reshape(200,2,4) for label in labels],axis=1)
        for k in ("pixel","other_pixel","valid","nonempty","copy","geo")}
    assert all(v.shape==(200,4,2,4) and np.isin(v,[0,1]).all() for v in z.values())
    assert np.all(z["pixel"]+z["other_pixel"]<=z["nonempty"]) and np.all(z["nonempty"]<=z["valid"])
    return z
def features(z):
    x={}
    for k,a in z.items():
        x[k]=a.mean((1,2,3))
        for selection,ids in (("match",[0,3]),("change",[1,2])):
            for j,o in enumerate(ORDERS):
                x[k+"_"+selection+o]=a[:,j][:,:,ids].mean((1,2))
            x[k+"_"+selection]=a[:,:,:,ids].mean((1,2,3))
    x["all32"]=z["pixel"].min((1,2,3))
    return x
def teachers(pins):
    table={};history={};prompts={}
    for label,m in TEACHERS.items():
        panels,history[label]=old.record(m,"Coin",pins,{})
        teacher=f.t.context(m,SEED,"Clauses")
        assert teacher[3]["origin"]==history[label]["parent"]
        tk=q.r.CachedSize(c.get_tokenizer(m))
        _,_,meta=f.prompts(tk,teacher[0])
        now=st.check(1115,m,SEED,"Coin",pins)["details"]["plans"]
        for k,data in meta.items():
            assert prompts.setdefault(k,data["prompts"])==data["prompts"]
            assert all(v==now[k][field] for field,v in data.items())
        table[label]=matrices(panels)
    return table,history,prompts
def strata(table):
    masks={}
    x=table["M"];y=table["O"]
    m=(x["other_pixel"]*y["pixel"]).astype(bool)
    o=(y["other_pixel"]*x["pixel"]).astype(bool)
    assert not (m&o).any()
    masks["behavior"]=dict(M=m,O=o)
    c0=np.zeros_like(m);d0=np.zeros_like(m)
    c0[:,1,:,[0,3]]=True
    d0[:,2:,:,[1,2]]=True
    assert c0.sum()==800 and d0.sum()==1600 and not (c0&d0).any()
    masks["language"]=dict(M=c0,O=d0)
    return masks
def learner(m,policy,pins,protocol):
    fixed={};info={};rows={};records={}
    for teacher in TEACHERS:
        a=policy+teacher
        task,ref,tables,sig=f.context(m,SEED,a)
        if not records:
            tk=q.r.CachedSize(c.get_tokenizer(m))
            bank=f.bank(tk,task,tables,sig["plan"])
            ids,ptr,meta=f.prompts(tk,task)
            assert protocol=={k:x["prompts"] for k,x in meta.items()}
        rows0,details=f.assign(bank,tables,sig["plan"],a)
        details.update(tests=meta,eval=hx(ids),ptr=hx(ptr))
        z=st.check(1128,m,SEED,a,pins)
        proof=read(c.dest(1128,m,SEED,a)/"checked.json");folder=c.folder(1128,m,SEED,a,proof["gpu"])
        seal=read(folder/"sealed.json")
        assert proof["sealed"]==sha(folder/"sealed.json") and proof["gpu"]==seal["job"]
        assert seal["sig"]==sig and seal["hashes"]==origin.base.assets(folder)
        assert proof["registration"]==c.pins([receipt.HERE,receipt.DOC])
        log=folder/("executed_"+proof["cpu"]+".json")
        assert proof["executed"]==c.pins([log])==z["executed"]
        pins.update(sig["files"]);pins.update(seal["hashes"]);pins.update(proof["registration"])
        pins.update(c.pins([folder/"sealed.json",log]))
        assert seal["details"]==z["details"]==details and seal["steps"]==z["steps"]==hx(rows0)
        l.checkbill(seal["bill"],rows0)
        assert z["padded"]==seal["bill"]["padded"]
        for k in ("initial","trained"):assert z[k]==seal[k]
        for k,v in dict(initial=z["initial"],padded=z["padded"],design=details["fixed"],cost=details["cost"],
                        evaluation=details["eval"],prompts=meta,indices=hx(ptr)).items():
            assert fixed.setdefault(k,v)==v
        assert ptr==read(folder/"pointers.json")
        preds=read(folder/"predictions.json");images=read(log)
        assert len(preds)==6400 and len(images)==z["calls"]
        assert set(images)=={i for panel in z["panels"].values() for i in panel["transactions"] if i}
        for k,panel in z["panels"].items():
            assert panel["outputs"]==hx([preds[i] for i in ptr[k]])
            seq=panel["transactions"]
            assert len(seq)==1600 and list(map(bool,seq))==np.asarray(panel["grades"]["valid"]).ravel().tolist()
            assert [bool(x and images[x]["foreground"]) for x in seq]==np.asarray(panel["grades"]["nonempty"]).ravel().tolist()
        records[teacher]=dict(gpu=proof["gpu"],cpu=proof["cpu"],steps=z["steps"],
                trained=z["trained"],different=details["changes"],retained=details["retained"])
        rows[teacher]=matrices(z["panels"])
        info[teacher]=features(rows[teacher])
    assert records["O"]["steps"]!=records["M"]["steps"] and records["O"]["retained"]!=records["M"]["retained"]
    info["M-O"]={k:v-info["O"][k] for k,v in info["M"].items()}
    return rows,info,dict(common=fixed,arms=records)
def score(masks,entries):
    counts={k:dict(calls=int(mask.sum()),clusters=int(mask.any((1,2,3)).sum())) for k,mask in masks.items()}
    supported=all(x["calls"]>=32 and x["clusters"]>=10 for x in counts.values())
    rng=np.random.default_rng(11282026)
    draws=rng.multinomial(200,np.full(200,1/200.),size=10000).astype(float)
    n={k:mask.sum((1,2,3)) for k,mask in masks.items()}
    den={k:draws@v for k,v in n.items()}
    use=(den["M"]>0)&(den["O"]>0)
    def analyze(x,y):
        a=np.asarray(x);assert a.shape==(len(entries),)
        lo,hi=(np.quantile(y[use],[.025,.975])*100).tolist() if supported else (None,None)
        return dict(mean=float(a.mean()*100),by_fit=(100*a).tolist(),lo=lo,hi=hi)
    results={}
    if min(x["calls"] for x in counts.values())>0:
        for metric in ("other_pixel","pixel","valid","copy","geo"):
            records={};all0=[];boot=[]
            for k,mask in masks.items():
                other="O" if k=="M" else "M"
                levels={};samples={}
                for label in (k,other):
                    values=np.stack([(entry[label][metric]*mask).sum((1,2,3)) for entry in entries])
                    levels[label]=values.sum(1)/n[k].sum()
                    samples[label]=(draws@values.mean(0))/np.maximum(1,den[k])
                a=levels[k]-levels[other];y=samples[k]-samples[other]
                all0.append(a);boot.append(y)
                records[k]={label:analyze(levels[label],samples[label]) for label in (k,other)}
                records[k]["own_minus_other"]=analyze(a,y)
            records["balanced"]=analyze(np.mean(all0,0),np.mean(boot,0))
            results[metric]=records
    return dict(counts=counts,supported=supported,draws=int(use.sum()),results=results)
def main(tag,mm,policy="Random"):
    models=mm.split(",")
    assert len(set(models))==len(models) and set(models)<=set(f.STUDENTS) and policy in f.POLICIES
    pins=c.pins([HERE,f.HERE,f.DOC,f.LOCK,Path(st.__file__),old.HERE,Path(p.__file__),Path(b.__file__)])
    tb,origin0,test=teachers(pins)
    task,_=d.checked();units=[x["key"] for x in task["Dual"]]
    masks=strata(tb);allx=[];checks={};cols={}
    for m in models:
        x,info,checks[m]=learner(m,policy,pins,test)
        allx.append(x)
        for k,v in info.items():cols.setdefault(k,[]).append(v)
        print(m,[round(x[t]["other_pixel"].mean()*100,2) for t in "MO"],flush=True)
    report={k:p.batch(units,np.ones(200,bool),p.combine(v),seed=11282026) for k,v in cols.items()}
    ref={k:{metric:float(v.mean()*100) for metric,v in features(t).items()} for k,t in tb.items()}
    diffs={k:score(v,allx) for k,v in masks.items()}
    st.export(c.P/"1128"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=pins,policy=policy,
             checks=checks,students=models,teachers=origin0,reference=ref,report=report,conditions=diffs))
def test():
    table={k:{m:np.zeros((200,4,2,4)) for m in ("other_pixel","pixel","valid","copy","geo")} for k in "MO"}
    for i,key in enumerate("MO"):
        table[key]["other_pixel"][:,i]=1
        table[key]["pixel"][:,1-i]=1
    v=strata(table)
    for set0 in v.values():
        own=score(set0,[table,table])
        assert own["supported"]
    assert score(v["behavior"],[table])["results"]["other_pixel"]["balanced"]["mean"]==100
    one=score(v["behavior"],[{"M":table["O"],"O":table["O"]}])
    assert one["results"]["other_pixel"]["balanced"]["hi"]==0
    table["M"]["pixel"]*=0
    assert not score(strata(table)["behavior"],[table])["supported"]
    print("passed")
if __name__=="__main__":{"main":main,"test":test}[sys.argv[1]](*sys.argv[2:])

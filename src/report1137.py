"""Analyze support completion and four-way parity with paired map execution."""
import os,sys
from pathlib import Path
import numpy as np
import arrays1137 as f
import report1128 as r
from arrays1137 import c,l,q,d,read,sha,hx,st,SEED,ORDERS,ROOT,origin,receipt
from report1128 import p
HERE=Path(__file__).resolve()
def check(n,m,role,arm,pins,pool,mem):
    a=role+arm
    task,ref,tables,sig=f.context(n,m,SEED,a)
    tk=mem["tk"]
    if "bank" not in mem:
        mem["bank"]=f.bank(n,tk,task,tables,sig["plan"])
        mem["test"]=f.prompts(tk,task,sig["plan"]["role"])
    ids,ptr,meta=mem["test"]
    rows,details=f.assign(mem["bank"],tables,sig)
    details.update(tests=meta,eval=hx(ids),ptr=hx(ptr))
    z=st.check(n,m,SEED,a,pins)
    proof=read(c.dest(n,m,SEED,a)/"checked.json");folder=c.folder(n,m,SEED,a,proof["gpu"])
    seal=read(folder/"sealed.json")
    assert proof["sealed"]==sha(folder/"sealed.json") and proof["gpu"]==seal["job"]
    assert seal["sig"]==sig and seal["hashes"]==origin.base.assets(folder)
    assert proof["registration"]==c.pins([receipt.HERE,receipt.DOC])
    log=folder/("executed_"+proof["cpu"]+".json")
    assert proof["executed"]==c.pins([log])==z["executed"]
    pins.update(sig["files"]);pins.update(seal["hashes"]);pins.update(proof["registration"])
    pins.update(c.pins([folder/"sealed.json",log]))
    assert seal["details"]==z["details"]==details and seal["steps"]==z["steps"]==hx(rows)
    l.checkbill(seal["bill"],rows)
    assert z["padded"]==seal["bill"]["padded"]
    for k in ("initial","trained"):assert z[k]==seal[k]
    for k,v in dict(initial=z["initial"],padded=z["padded"],design=details["fixed"],cost=details["cost"],
                    evaluation=details["eval"],prompts=meta,indices=hx(ptr)).items():
        assert pool.setdefault(k,v)==v
    assert ptr==read(folder/"pointers.json")
    preds=read(folder/"predictions.json");images=read(log)
    assert len(preds)==6400 and len(images)==z["calls"]
    assert set(images)=={i for panel in z["panels"].values() for i in panel["transactions"] if i}
    for k,panel in z["panels"].items():
        assert panel["outputs"]==hx([preds[i] for i in ptr[k]])
        seq=panel["transactions"]
        assert len(seq)==1600 and list(map(bool,seq))==np.asarray(panel["grades"]["valid"]).ravel().tolist()
        assert [bool(x and images[x]["foreground"]) for x in seq]==np.asarray(panel["grades"]["nonempty"]).ravel().tolist()
    info=dict(gpu=proof["gpu"],cpu=proof["cpu"],steps=z["steps"],trained=z["trained"],
        changes=details["changes"],retained=details["retained"],device=read(folder/"environment.json")["device"])
    panels={k.replace("Text","Named"):v for k,v in z["panels"].items()}
    return r.matrices(panels),info
def contrast(x,y):
    return {k:v-y[k] for k,v in x.items()}
def parity(z):
    assert ORDERS==("FF","FR","RF","RR")
    x=r.features(z)
    change=np.array([0,1,1,0])
    odd=np.logical_xor(change[:,None,None],change[None,None,:])
    mask=np.repeat(odd,2,axis=1)
    assert mask.shape==(4,2,4) and mask.sum()==16
    for key,values in z.items():
        x[key+"_even"]=values[:,~mask].mean(1)
        x[key+"_odd"]=values[:,mask].mean(1)
        if key in ("pixel","valid","other_pixel"):
            for j,name in enumerate(ORDERS):
                for h,cell in enumerate(("AA","AB","BA","BB")):
                    x[key+"_"+name+cell]=values[:,j,:,h].mean(1)
        assert np.allclose((x[key+"_even"]+x[key+"_odd"])/2,x[key])
    return x
def cross(data):
    vals={arm:parity(z) for arm,z in data.items()}
    pooled={k:(v+vals["O"][k])/2 for k,v in vals["E"].items()}
    vals["A-mean"]=contrast(vals["A"],pooled)
    vals["E-O"]=contrast(vals["E"],vals["O"])
    effect={}
    for k in data["E"]:
        for side,direction in (("even",1),("odd",-1)):
            key=k+"_"+side
            effect[key]=direction*vals["E-O"][key]
        effect[k]=(effect[k+"_even"]+effect[k+"_odd"])/2
    vals["interaction"]=effect
    return vals
def bridge(data,masks):
    rest=~(masks["M"]|masks["O"])
    assert rest.sum()==6400-1157-309
    x={}
    for k,z in data.items():
        metrics=r.features(z)
        x[k]=metrics
    for a,b in PATHS:x[a+"-"+b]=contrast(x[a],x[b])
    return x
PATHS=("MO","MB","BO","BS","BF","SO","FS")
def main(tag,mm,role):
    n=1137 if role=="Bridge" else 1138
    assert role in f.ROLES[n]
    pins=c.pins([HERE,r.HERE,Path(p.__file__),Path(st.__file__),f.LOCK[n]])
    task,_=d.checked();units=[x["key"] for x in task["Dual"]]
    assert len(set(units))==len(units)==200
    ms=mm.split(",")
    assert len(ms)==len(set(ms)) and ms
    endpoints={};extra={}
    if n==1137:
        import matched1137
        matched1137.enable()
        base=c.P/"1128/primary.json";prior=read(base);pins.update(c.pins([base]))
        assert all(sha(ROOT/k)==v for k,v in prior["pins"].items())
        tb,history,proto=r.teachers(pins)
        assert history==prior["teachers"]
        masks=r.strata(tb)["behavior"]
        assert set(ms)<=set(prior["students"])
    records={};items=[];stats={}
    for m in ms:
        f.maps.old.register(m)
        pool={};data={};evidence={}
        if n==1137:
            data,_,endpoints[m]=r.learner(m,"Random",pins,proto)
            assert endpoints[m]==prior["checks"][m]
            pool.update(endpoints[m]["common"])
        memory={"tk":q.r.CachedSize(c.get_tokenizer(m))}
        for a in f.ARMS[n]:
            data[a],evidence[a]=check(n,m,role,a,pins,pool,memory)
        assert len({v["device"] for v in evidence.values()})==1
        assert len({v["steps"] for v in evidence.values()})==len(evidence)
        assert len({v["retained"] for v in evidence.values()})==len(evidence)
        records[m]=dict(common=pool,arms=evidence)
        if n==1137:
            for a in ("RandomM","RandomO"):
                job=read(c.dest(1128,m,SEED,a)/"checked.json")["gpu"]
                assert evidence["B"]["device"]==read(c.folder(1128,m,SEED,a,job)/"environment.json")["device"]
        v=bridge(data,masks) if n==1137 else cross(data)
        for k,vals in v.items():stats.setdefault(k,[]).append(vals)
        items.append(data)
        print(m,[(k,round(row["pixel"].mean()*100,3)) for k,row in v.items()],flush=True)
    if n==1137:
        for a,b in PATHS:
            x=[dict(M=item[a],O=item[b]) for item in items]
            extra[a+"-"+b]=r.score(masks,x)
            other=masks["M"]|masks["O"]
            extra[a+"-"+b]["remaining"]=r.score(dict(M=~other,O=other),x)["results"]
        for metric in ("other_pixel","pixel"):
            for k in ("M","O","balanced"):
                def effect(z):
                    block=z["results"][metric][k]
                    return np.asarray((block if k=="balanced" else block["own_minus_other"])["by_fit"])
                assert np.allclose(effect(extra["M-O"]),effect(extra["M-B"])+effect(extra["B-O"]))
                assert np.allclose(effect(extra["M-O"]),[effect(prior["conditions"]["behavior"])[prior["students"].index(m)] for m in ms])
    report={k:p.batch(units,np.ones(200,bool),p.combine(v),seed=10000*n+2026) for k,v in stats.items()}
    st.export(c.P/str(n)/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=pins,students=ms,
                          role=role,checks=records,endpoints=endpoints,conditions=extra,report=report))
def test():
    mask=np.array([0,1,1,0]);flag=np.logical_xor(mask[None,:,None,None],mask[None,None,None,:])
    odd=(flag*np.ones((200,4,2,4))).astype(float)
    def mock(z):
        return dict(pixel=z,other_pixel=1-z,valid=0*z+1)
    result=cross(dict(E=mock(1-odd),O=mock(odd),A=mock(odd*0+1)))
    assert result["interaction"]["pixel"].min()==1 and result["interaction"]["other_pixel"].max()==-1
    assert result["A-mean"]["all32"].min()==1 and result["A-mean"]["pixel"].max()==.5
    masks={k:np.zeros_like(odd,bool) for k in "MO"}
    masks["M"].ravel()[:1157]=True;masks["O"].ravel()[-309:]=True
    x=bridge({k:mock(odd*0+1) for k in "MOBFS"},masks)
    assert np.isclose(x["B"]["pixel"].mean(),1.) and x["S-O"]["pixel"].max()==0
    print("1137 and 1138 passed")
if __name__=="__main__":{"main":main,"test":test}[sys.argv[1]](*sys.argv[2:])

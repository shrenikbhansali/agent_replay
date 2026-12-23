"""Create a fixed one-attempt stream and complete histories after the 1141 receipt checks."""
from pathlib import Path
import sys,os
import numpy as np
import send1141 as v
from send1141 import c,d,q,maps,st,l,ROOT,MODELS,ORDERS,sha,read,hx,SEED
HERE=Path(__file__).resolve()
LOCK=c.P/"1141/locked.json"
RULES=("Once","Full","Unit")
def odd(j):
    return bool((j&1)^((j>>1)&1)^((j>>2)&1)^((j>>3)&1))
def decode(j):
    return divmod(j//4,2),ORDERS[j%4]
def counts(y):
    assert y.shape==(256,16)
    return y.sum(0).reshape(4,4).tolist()
def fraction(x,n):
    ev=np.array([not odd(i) for i in range(16)])
    assert (~ev).sum()==ev.sum()==8
    assert n.dtype==bool and np.all((x==0)|n)
    return {"E":float(x[:,ev].sum()/n[:,ev].sum()),"O":float(x[:,~ev].sum()/n[:,~ev].sum()),
            "all":float(x.sum()/n.sum())}
def teacher(data):
    base=data["E"]["stream"]
    targets=data["E"]["design"]["targets"]
    assert len(targets)==1024 and base==data["O"]["stream"]
    assert data["E"]["design"]==data["O"]["design"]
    ig=np.array(base["attempt"],int)
    assert ig.shape==(256,) and (ig>=0).all() and (ig<16).all()
    one=np.arange(16)[None,:]==ig[:,None]
    assert one.sum()==256
    y={};changed={};exact={}
    for a,r in data.items():
        selections=r["selection"]
        literal=np.array([selections[o]["literal"] for o in ORDERS]).T
        canonical=np.array([selections[o]["canonical"] for o in ORDERS]).T
        allowed=np.array([selections[o]["labels"] for o in ORDERS]).reshape(4,1024).T.astype(bool)
        assert np.all((canonical!="")==allowed) and np.all((literal!="")==allowed)
        assert np.all(~allowed|(canonical==np.array(targets)[:,None]))
        y[a]=allowed.reshape(256,16)
        changed[a]=(literal!=canonical).reshape(256,16)
        exact[a]=int(allowed.sum())
    common=(y["E"].reshape(1024,4).any(1)&y["O"].reshape(1024,4).any(1))
    pair={}
    for rule in RULES:
        n=one if rule=="Once" else np.ones_like(one)
        detail={};tot={}
        for a,yes in y.items():
            nz=n&yes
            if rule=="Unit":
                support=nz.reshape(1024,4)&common[:,None]
                weights=(support/np.maximum(1,support.sum(1))[:,None]).reshape(256,16)
                assert np.allclose(weights.reshape(1024,4).sum(1),common)
            else:weights=nz.astype(float)
            assert np.all(weights>=0) and np.all((weights>0)<=nz)
            use=weights>0;tot[a]=use
            key=hx([[i,targets[i],round(float(w),8)] for i,w in enumerate(weights.reshape(1024,4).sum(1))])
            detail[a]=dict(h=hx(weights.tolist()),weights=weights.tolist(),frequency=counts(weights),
                        available=int(nz.sum()),credited=int(use.sum()),reformatted=int((changed[a]&use).sum()),
                        mass=round(float(weights.sum()),8),edits=int(use.any(1).sum()),answer_identity=key,
                        rate=fraction(nz,n),semantic=int(use.reshape(1024,4).any(1).sum()))
        if rule=="Unit":assert len({t["answer_identity"] for t in detail.values()})==1
        e,o=(detail[a]["rate"] for a in "EO")
        effect=[100*(e["E"]-o["E"]),100*(o["O"]-e["O"])]
        pair[rule]=dict(arms=detail,both=int((tot["E"]&tot["O"]).sum()),attempts=counts(n),
            neither=int((n&~(tot["E"]|tot["O"])).sum()),discordant=int((tot["E"]^tot["O"]).sum()),
            even=effect[0],odd=effect[1],interaction=sum(effect)/2)
    return pair
def size(stream,plan,rules):
    for n in (4,8,16,32,64,128,256):
        if all(np.asarray(p[rule]["arms"][a]["weights"])[stream["order"]].reshape(-1,n*16).sum(1).min()>0
                for p in plan.values() for rule in rules for a in "EO"):
            return n
    raise ValueError("no approvals")
def lock():
    pins=c.pins([HERE,v.HERE,*v.DOC,Path(st.__file__)])
    checks={};by={};meta={}
    for m in MODELS:
        data={}
        for a in "EO":
            task,ref,z=v.history(m,a,pins,True)
            assert meta.setdefault("stream",z["stream"])==z["stream"]
            assert meta.setdefault("targets",z["design"]["targets"])==z["design"]["targets"]
            text={o:z["design"]["forms"][o]["prompts"] for o in ORDERS}
            assert meta.setdefault("text",text)==text
            data[a]=z
            checks[m+a]=dict(steps=z["steps"],trained=z["trained"],
                            gpu=read(c.dest(1141,m,SEED,a)/"checked.json")["gpu"])
        by[m]=teacher(data)
        for rule,record in by[m].items():
            print(m,rule,*[round(record[k],3) for k in ("even","odd","interaction")],
                [(x["credited"],x["reformatted"]) for x in record["arms"].values()],
                record["both"],record["discordant"],flush=True)
    bins={k:size(meta["stream"],by,("Once",) if k=="Once" else ("Full","Unit")) for k in RULES}
    print("bin size",bins,flush=True)
    st.export(LOCK,dict(job=os.environ["SLURM_JOB_ID"],pins=pins,checks=checks,plan=by,
                        stream=meta["stream"],design=hx(meta),bins=bins))
def test():
    task,ref=d.checked()
    stream=v.streams(task)
    y=[hx(d.form(d.intended(x,w,cur))) for x,w,cur,p in d.sequence(task,"practice")]
    def example(a):
        sel={}
        for k,o in enumerate(ORDERS):
            arr=np.array([not odd((j%4)*4+k) for j in range(1024)])
            if a=="O":arr=~arr
            val=[y[j] if ok else "" for j,ok in enumerate(arr)]
            sel[o]=dict(canonical=val,literal=val,labels=arr.reshape(256,4).astype(int).tolist())
        return dict(stream=stream,design=dict(targets=y),selection=sel)
    data={a:example(a) for a in "EO"};scores=teacher(data)
    for rule,test in scores.items():
        assert test["interaction"]==100 and test["both"]==test["neither"]==0
        assert test["discordant"]==(256 if rule=="Once" else 4096)
        if rule=="Unit":assert all(t["mass"]==1024 for t in test["arms"].values())
    assert size(stream,{"dummy":scores},("Unit","Full"))==4
    print("test passed",size(stream,{"dummy":scores},("Once",)),flush=True)
if __name__=="__main__":
    {"lock":lock,"test":test}[sys.argv[1]]()


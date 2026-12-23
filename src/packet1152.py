"""Extract small numeric arrays from a declared subset of verified development reports."""
from pathlib import Path
import io,json,hashlib,os,sys
import numpy as np
HERE=Path(__file__).resolve()
ROOT=HERE.parents[1]
P=ROOT/"results/program"
TARGET=P/"1152"
pins={}
def digest(b):return hashlib.sha256(b).hexdigest()
def hx(x):return digest(json.dumps(x,allow_nan=False,sort_keys=True,separators=(",",":")).encode())
def load(path,report=None,*,raw=False):
    k=str(path.relative_to(ROOT))
    b=path.read_bytes()
    h=digest(b)
    if report is not None:assert report["pins"][k]==h,k
    assert pins.setdefault(k,h)==h
    return b if raw else json.loads(b)
def result(k):
    data=load(P/(k+".json"))
    assert data["pins"] and data["job"]
    return data
def readfold(report,n,m,s,arm):
    p=P/str(n)/m/s/arm
    a=load(p/"checked.json",report);b=load(p/"summary.json",report)
    assert pins[str((p/"summary.json").relative_to(ROOT))]==a["summary"]
    assert (b["model"],b["arm"],b["seed"])==(m,arm,s)
    return b
def binary(x):
    x=np.array(x)
    assert np.isin(x,[0,1]).all()
    return x.astype(np.uint8)
def flags(block,fields):
    x=binary([block[k] for k in fields])
    assert len(fields)<=8
    return np.packbits(x,axis=0,bitorder="little")[0]
def map_flags(z):
    a=z["grades"]
    x=flags(a,("pixel","other_pixel","valid","copy","nonempty","exact"))
    assert x.shape==(200,8)
    return x
def orders(z):
    return np.stack([map_flags(z["Named"+o+"_Dual"]) for o in ("FF","FR","RF","RR")],1)
def group(ids):
    _,index=np.unique(ids,return_inverse=True)
    return index.astype(np.uint16)
def archive(arrays,key,m,protocol):
    letters,seed,n,n_approved,orig={"G":(("Min","One","Coin"),"106601",249,229,1095),
               "D":(("Min","Coin"),"94301",164,114,1096)}[key]
    lock=result(str(orig)+"/locked")
    policies=load(P/"1106/locked.json",protocol)["domains"][key]["policies"]
    chosen=lock["groups"][lock["task"]]
    ids=lock["design"]["keys"]
    order=sorted(chosen["kept"],key=lambda i:hx([str(orig)+" order",seed,ids[i]]))
    approval=binary(lock["masks"]["ms24"])[order]
    assert approval.shape==(n,4) and approval.all(1).sum()==n_approved
    targets=np.array(lock["design"]["targets"]).reshape(-1,2,2)[order]
    assert np.array_equal(targets[:,:,0],targets[:,:,1])
    w=binary([[i in policies[k]["updated"] for i in order] for k in letters])
    assert len({policies[k]["literal"] for k in letters})==1
    assert w.sum(1).tolist()==([0,1,103] if key=="G" else [0,53])
    assert np.all(binary([[1,0,0,1],[0,1,1,0]])[w]<=approval[None,:,:])
    coin=dict(zip(chosen["kept"],chosen["assignment"]["ms24"],strict=True))
    assert [coin[i] for i in order]==w[-1].tolist()
    assert protocol["students"]==m
    arrays[key+"_support"]=approval
    arrays[key+"_choice"]=w
    plots=[];extra=[]
    for model in m:
        row=[];alias=[]
        fixed=protocol["checks"][model]["fixed"]
        assert fixed["literal"]==policies["Min"]["literal"]
        for j,k in enumerate(letters):
            cond=protocol["checks"][model]["arms"][k]
            b=readfold(protocol,cond["archive"],model,seed,cond["arm"])
            assert b["initial"]==fixed["initial"] and b["cost"]==fixed["cost"]
            assert all(b["details"][e]==fixed[e] for e in ("answers","hist","physical","targets","full_order"))
            assert b["details"]["conversion"]==int(w[j].sum()) and b["details"]["failed"]==0
            if key=="G":
                row.append(map_flags(b["panels"]["Dual"]))
                alias.append(map_flags(b["panels"]["Alias"]))
            else:
                row.append(flags(b["grades"],("X","validX","otherX","alignedX","C","D","parsedX","other_goldX")))
        plots.append(row)
        if alias:extra.append(alias)
    arrays[key+"_tests"]=np.array(plots)
    if extra:arrays["G_alias"]=np.array(extra)
    return order

def main():
    assert __debug__
    load(HERE,raw=True);load(ROOT/"notes/1152_pre.md",raw=True)
    geo=result("1106/seven");dia=result("1106/dseven");adam=result("1119/seven")
    parity=result("1138/five");relay=result("1142/once");bridge=result("1141/locked")
    single=result("1107/granite");sample=result("1107/sample");probe=result("1108/all")
    full=[*geo["students"]];five=["o37","gr8","olmo7","phi14","olmo13"]
    assert full==["o37","gr8","olmo7","olmo13","phi14","ms24","o332"]==adam["students"]
    fixture=load(P/"1066/task.json",parity)["task"]
    units=load(P/"942/stream.json")
    assert pins["results/program/942/stream.json"]==load(P/"942/checked.json")["stream"]
    maps=group([r["key"] for r in fixture["Dual"]])
    dialogue=group([r["dialogue"] for r in units["dev_eval"]])
    assert maps.shape==(200,) and dialogue.shape==(730,) and len(set(dialogue))==320
    arrays=dict(G_group=maps,D_group=dialogue)
    order=archive(arrays,"G",full,geo)
    archive(arrays,"D",full,dia)
    print("initial",list(arrays))
    def item(n,m,a,doc):
        return readfold(doc,n,m,"106601",a)["panels"]
    states=[]
    for m in full:
        b=item(1119,m,"Adam",adam)
        states.append([map_flags(b[k]) for k in ("A","O","AA","AO","OA","OO")])
    arrays["optimizer"]=np.array(states)
    assert np.array_equal(arrays["optimizer"][:,[2,5]],arrays["G_tests"][:,:2])
    choice=result("1138/locked")["plans"]["Named"]["choices"]
    arrays["training"]=binary([choice[h] for h in "EOA"])
    arrays["wording"]=np.array([[orders(item(1138,m,"Named"+h,parity)) for h in "EOA"] for m in five])
    pairs=relay["totals"]["all"]["pairs"]
    assert pairs==[[t,m] for t in five for m in five if t!=m]
    arrays["pairs"]=np.array([[five.index(x),five.index(y)] for x,y in pairs],dtype=np.uint8)
    arrays["students"]=np.array([[orders(item(1142,m,"Once_"+t+"_"+h,relay)) for h in "EO"] for t,m in pairs])
    attempted=bridge["stream"]["attempt"]
    assert len(attempted)==256 and min(attempted)>=0 and max(attempted)<16
    arrays["attempt"]=np.asarray(attempted,np.uint8)
    masks=[]
    for t in five:
        r=bridge["plan"][t]["Once"]["arms"]
        a=binary([r[h]["weights"] for h in "EO"])
        assert a.shape==(2,256,16)
        z=a[:,range(256),attempted]
        assert z.sum()==a.sum()
        for m in five:
            if m==t:continue
            for i,h in enumerate("EO"):
                arm=relay["checks"][m]["arms"][t][h]
                assert arm["cost"]["nonzero"]==z[i].sum() and arm["answers"]==r[h]["answer_identity"]
        masks.append(z)
    arrays["approval"]=np.array(masks)
    print("treatments",list(arrays))
    assert sample["models"]==full
    arrays["sample"]=np.asarray([[[x["change"][k] for k in ("copy_X","pixel_X","valid","pixel_all")] for x in
          sample["results"][m]["records"]] for m in full],float)
    assert arrays["sample"].shape==(7,24,4)
    pairs=single["results"]["gr8"]["records"]
    assert pairs[:24]==sample["results"]["gr8"]["records"]
    assert {x["case"]["index"] for x in pairs}|{107}=={j for j,k in zip(order,arrays["G_support"].all(1)) if k}
    coefs=probe["values"]["gr8"]["coef"]
    census=[]
    for rec in pairs:
        info=rec["case"]
        j=info["index"]
        step=order.index(j)//4+1
        assert step==info["step"]
        k=("width","height","size","background").index(info["edit"])
        y=rec["metrics"]
        scores=coefs[str(j)]
        census.append([j,step,k,y["copy_X"],y["pixel_X"],y["valid"],y["pixel_all"],
                       scores["Loss"],scores["X3"],scores["first3"]])
    arrays["census"]=np.array(census)
    arrays["G_index"]=np.array(order,np.uint16)
    assert order.index(107)//4+1==18
    raw=io.BytesIO()
    for k,v in arrays.items():assert v.dtype.kind in "uf" and np.isfinite(v).all(),k
    np.savez_compressed(raw,**arrays)
    path=TARGET/"outcomes.npz"
    shape={k:list(t.shape) for k,t in arrays.items()}
    print(shape)
    payload=raw.getvalue();checksum=digest(payload)
    if path.exists():assert path.read_bytes()==payload
    else:
        with path.open("xb") as fd:fd.write(payload)
    with (TARGET/"export.json").open("x") as stream:
        json.dump(dict(pins=pins,job=os.environ["SLURM_JOB_ID"],shapes=shape,outcomes=checksum),stream,sort_keys=True)
    print("completed",len(payload),checksum)
if __name__=="__main__":main()

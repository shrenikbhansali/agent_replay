"""Check every credit, step and exposure, then measure the effect of training order."""
from pathlib import Path
import sys,os
import numpy as np
import order1144 as f
from order1144 import c,l,st,hx,read,sha,q,ROOT,SEED,origin,receipt
import report1142 as ancestor
from report1137 import p,r
HERE=Path(__file__).resolve()
def check(m,a,pins,pool,mem):
    n=1144
    v=f.context(m,SEED,a);sig=v[-1]
    if "x" not in mem:
        tk=q.r.CachedSize(c.get_tokenizer(m))
        mem["x"]=f.inputs(tk,*v)
    rows,ids,ptr,details=f.assign(*mem["x"],a)
    assert details["pass_order"]==sig["pass_order"]
    # Reconstruct the four input fields from each credited ID.
    for j,step in enumerate(rows):
        one=[]
        for key,x,y,w in step:
            label,code=key.split("_")
            cur,prev=divmod(int(label)%4,2)
            if w:
                bits=(prev,cur,int(code[0]=="R"),int(code[1]=="R"))
                assert sum(bits)%2==int(sig["pass_order"][j]=="O")
                one.append(bits)
        assert len(one)==8
        assert all(len(set(u[:k]+u[k+1:] for u in one))==8 for k in range(4))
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
    assert seal["bill"]["lr"]==sig["rate"]==f.rate()
    assert z["padded"]==seal["bill"]["padded"]
    for k in ("initial","trained"):assert z[k]==seal[k]
    for k,v in dict(initial=z["initial"],padded=z["padded"],design=details["fixed"],
                    device=read(folder/"environment.json")["device"]).items():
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
        order=details["pass_order"],retained=details["retained"],device=read(folder/"environment.json")["device"])
    return r.matrices(z["panels"]),info

def effects(data,styles):
    rows={}
    for style in styles:
        vals=ancestor.stats({h:data[style+h] for h in "EO"})
        for key,v in vals.items():rows[style+key]=v
        avg=rows[style+"mean"]={k:(x+vals["O"][k])/2 for k,x in vals["E"].items()}
        if style!="Block":
            rows[style+"-Block"]={k:x-rows["Blockmean"][k] for k,x in avg.items()}
    return rows

def main(tag,models,names):
    ms=models.split(",");styles=names.split(",")
    assert set(ms)<=set(f.f.u.STUDENTS) and len(set(ms))==len(ms)
    assert len(set(styles))==len(styles) and styles[0]=="Block" and set(styles)<=set(f.STYLES)
    n=1144
    pins=c.pins([HERE,f.HERE,ancestor.HERE,ancestor.earlier.HERE,r.HERE,Path(p.__file__),Path(st.__file__)])
    prior=read(f.SOURCE)["checks"]
    stats={};checks={}
    for m in ms:
        pool={};records={};mem={};points={}
        for name in styles:
            for h in "EO":
                a=name+h
                points[a],records[a]=check(m,a,pins,pool,mem)
        for k in ("steps","retained","order"):assert len({x[k] for x in records.values()})==2*len(styles)
        src=prior[m]
        assert pool["initial"]==src["common"]["initial"] and pool["device"]==src["arms"]["E"]["device"]
        assert pool["design"]["eval"]==src["common"]["evaluation"] and pool["design"]["ptr"]==src["common"]["indices"]
        assert pool["design"]["tests"]==src["common"]["prompts"]
        checks[m]=dict(common=pool,arms=records)
        v=effects(points,styles)
        for k,row in v.items():stats.setdefault(k,[]).append(row)
        print(m,[round(100*v[q+"interaction"]["pixel"].mean(),2) for q in styles],flush=True)
    task,_=f.f.d.checked()
    units=[v["key"] for v in task["Dual"]]
    assert len(set(units))==len(units)==200
    report={k:p.batch(units,np.ones(200,bool),p.combine(data),seed=11442026) for k,data in stats.items()}
    st.export(c.P/str(n)/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],students=ms,styles=styles,
          pins=pins,report=report,checks=checks))
def test():
    for k in f.ARMS:assert len(f.sequence(k))==128
    assert len(set(f.sequence(k) for k in f.ARMS))==8
    x=np.zeros((200,4,2,4),dtype=float)
    for i in range(4):
        for j in range(4):x[:,i,:,j]=int((i in (0,3))==(j in (0,3)))
    data={}
    for a in f.ARMS:
        v=x if a.endswith("E") else 1-x
        if a.startswith("Alternate"):v=np.ones_like(v)
        data[a]=dict(pixel=v,other_pixel=1-v,valid=x*0+1,nonempty=x*0+1)
    u=effects(data,f.STYLES)
    assert np.all(u["Blockinteraction"]["pixel"]==1) and np.all(u["Blockinteraction"]["other_pixel"]==-1)
    assert np.all(u["Alternate-Block"]["all32"]==1)
    assert np.all(u["Alternate-Block"]["pixel"]==.5) and np.all(u["Middle-Block"]["valid"]==0)
    print("synthetic contrasts passed")
if __name__=="__main__":
    {"main":main,"test":test}[sys.argv[1]](*sys.argv[2:])

"""Reconstruct the participant logs, verify the first pass, and measure the benefit of filling omissions."""
from pathlib import Path
import sys,os
import numpy as np
import repeat1147 as f,report1144 as base
from order1144 import c,l,st,hx,read,sha,q,ROOT,SEED,origin,receipt
import report1142 as ancestor
from report1137 import p,r
HERE=Path(__file__).resolve()
def check(m,a,pins,pool,mem):
    n=1147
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


def minus(x,y):
    assert x.keys()==y.keys()
    return {k:z-y[k] for k,z in x.items()}

def effects(data):
    rows={}
    for style in ("Repeat","Block"):
        vals=ancestor.stats({h:data[style+h] for h in "EO"})
        for key,v in vals.items():rows[style+key]=v
        rows[style+"mean"]={k:(x+vals["O"][k])/2 for k,x in vals["E"].items()}
    rows["RepeatA"]=ancestor.stats({"E":data["RepeatA"],"O":data["RepeatA"]})["E"]
    rows["Fill"]=minus(rows["Blockmean"],rows["Repeatmean"])
    rows["Mixture"]=minus(rows["RepeatA"],rows["Repeatmean"])
    rows["Both"]=minus(rows["Blockmean"],rows["RepeatA"])
    rows["Difference"]=minus(rows["Repeatinteraction"],rows["Blockinteraction"])
    for h,o in ("EO","OE"):
        rows["After"+h]=minus(rows["Block"+o],rows["Repeat"+h])
    for k in data["RepeatE"]:
        e,o=[rows["After"+h] for h in "EO"]
        seen=(e[k+"_even"]+o[k+"_odd"])/2
        omitted=(e[k+"_odd"]+o[k+"_even"])/2
        rows["Fill"][k+"_seen"]=seen
        rows["Fill"][k+"_omitted"]=omitted
        assert np.allclose((seen+omitted)/2,rows["Fill"][k])
        assert np.allclose(omitted-seen,rows["Repeatinteraction"][k]+rows["Blockinteraction"][k])
    return rows

def bill(n,m,a,r):
    return read(c.folder(n,m,SEED,a,r["gpu"])/"sealed.json")["bill"]

def traces(m,points,matched):
    checks={}
    for a,o in ("EO","OE"):
        new,old="Repeat"+a,"Block"+o
        rep=bill(1147,m,new,points[new]);blk=bill(1144,m,old,matched[old])
        tr={}
        for field in ("loss","grad"):
            x,y=[z[field][:64] for z in (rep,blk)]
            assert len(x)==len(y)==64
            tr[field]=dict(equal=x==y,mismatch=sum(i!=j for i,j in zip(x,y,strict=True)),
                           error=float(np.max(np.abs(np.subtract(x,y)))),repeat=hx(x),block=hx(y))
        checks[a]=tr
    return checks

def main():
    prior=read(f.BLOCK)
    ms=prior["students"];assert len(ms)==5
    pins=c.pins([HERE,f.HERE,base.HERE,ancestor.HERE,ancestor.earlier.HERE,r.HERE,Path(p.__file__),Path(st.__file__)])
    stats={};checks={}
    for m in ms:
        pool={};records={};mem={};points={}
        for a in f.ARMS:
            points[a],records[a]=check(m,a,pins,pool,mem)
        for k in ("steps","retained","order"):assert len({x[k] for x in records.values()})==3
        src=prior["checks"][m]
        assert pool==dict(src["common"],design=f.common(src["common"]["design"]))
        old={};partners={}
        for sign,reverse in ("EO","OE"):
            arm="Block"+reverse
            points[arm],partners[arm]=base.check(m,arm,pins,old,{"x":mem["x"][:4]})
            rows=f.assign(*mem["x"],"Repeat"+sign)[0]
            other=f.t.assign(*mem["x"][:4],arm)[0]
            assert rows[:64]==other[:64] and all(x!=y for x,y in zip(rows[64:],other[64:],strict=True))
        assert old==src["common"] and partners==src["arms"]
        matches=traces(m,records,partners)
        checks[m]=dict(common=pool,arms=records,matched=partners,prefix=matches)
        v=effects(points)
        for k,row in v.items():stats.setdefault(k,[]).append(row)
        print(m,round(100*v["Fill"]["all32"].mean(),2),round(100*v["Difference"]["pixel"].mean(),2),flush=True)
    task,_=f.t.f.d.checked()
    units=[v["key"] for v in task["Dual"]]
    assert len(set(units))==len(units)==200
    report={k:p.batch(units,np.ones(200,bool),p.combine(data),seed=11472026) for k,data in stats.items()}
    for k,y in prior["report"].items():
        for col,v in y["levels"].items():
            assert v["by_fit"]==report[k]["levels"][col]["by_fit"]
    st.export(c.P/"1147/five.json",dict(job=os.environ["SLURM_JOB_ID"],students=ms,styles=["Repeat","Block"],
          pins=pins,report=report,checks=checks))
def test():
    x=np.zeros((200,4,2,4),dtype=float)
    for i in range(4):
        for j in range(4):x[:,i,:,j]=int((i in (0,3))==(j in (0,3)))
    data={}
    for a in list(f.ARMS)+["BlockE","BlockO"]:
        v=x if a=="RepeatE" else 1-x if a=="RepeatO" else np.ones_like(x)
        data[a]=dict(pixel=v,other_pixel=1-v,valid=x*0+1,nonempty=x*0+1)
    u=effects(data)
    assert np.all(u["Repeatinteraction"]["pixel"]==1) and np.all(u["Blockinteraction"]["pixel"]==0)
    assert np.all(u["Fill"]["all32"]==1) and np.all(u["Mixture"]["all32"]==1)
    assert np.all(u["Fill"]["pixel_omitted"]==1) and np.all(u["Fill"]["pixel_seen"]==0)
    assert np.all(u["Both"]["all32"]==0) and np.all(u["Difference"]["pixel"]==1)
    print("synthetic contrasts passed")
if __name__=="__main__":
    {"main":main,"test":test}[sys.argv[1]]()

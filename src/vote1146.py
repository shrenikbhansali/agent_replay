"""Split the benefit of voting into validity, plurality and a deterministic choice among ties."""
import os,sys,re
from pathlib import Path
from collections import Counter
import numpy as np
import caller1145 as u
from caller1145 import st,p,c,SEED,ROOT,d,hx,read,sha,ORDERS,origin,METRICS
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1146_pre.md"
REF=c.P/"1145/policies.json"
def reverse(text,rule):
    y=u.sorted_words(text,rule)
    unit=r"Position [12] gives (?:longitude|latitude)\."
    y,n=re.subn("("+unit+") ("+unit+")",r"\2 \1",y)
    assert n==2 and Counter(y.split())==Counter(text.split())
    return y
def verify(task):
    _,prompts,routes=u.links(task)
    assert hx(routes)==read(REF)["routes"]
    seq=d.sequence(task,"Dual")
    for r,key in (("Position","Descending"),("Name","Longitude")):
        ids=routes[key]=[3-j for j in routes[r]]
        for j,t in zip(ids,seq,strict=True):
            orig=[origin.changed(t,"Named",o) for o in ORDERS]
            assert all(reverse(x,r)==orig[j] for x in orig)
    return prompts,routes
def weights(tx):
    valid=np.asarray([bool(s) for s in tx])
    counts=Counter(v for v in tx if v)
    chosen,category=u.vote(tx)
    old=np.eye(4)[chosen]
    valid_pick=valid/valid.sum() if counts else old
    top=np.array([bool(s) and counts[s]==max(counts.values()) for s in tx]) if counts else np.zeros(4,bool)
    winners=top/top.sum() if counts else old
    if counts:
        labels=sorted({s for s in counts if counts[s]==max(counts.values())})
        assert all(np.isclose(sum(w for v,w in zip(tx,winners) if v==s),1/len(labels)) for s in labels)
    # A unique winning transaction can occur in several wordings.
    if category!="tie":assert all(tx[j]==tx[chosen] for j in np.flatnonzero(winners))
    return np.stack([old,valid_pick,winners],axis=0)
def compute(panels,ids):
    x=[panels["Named"+v+"_Dual"] for v in ORDERS]
    tx=list(zip(*(t["transactions"] for t in x),strict=True))
    assert len(tx)==1600
    y={key:np.stack([np.ravel(t["grades"][key]) for t in x],axis=1) for key in METRICS}
    assert all(t.shape==(1600,4) for t in y.values())
    for j,items in enumerate(tx):
        for t in set(items):
            subset=[i for i,v in enumerate(items) if v==t]
            for k,v in y.items():assert len({v[j,h] for h in subset})==1
    w=np.stack([weights(t) for t in tx],axis=1)
    rules=dict(zip(("Vote","Valid","Plurality"),w,strict=True))
    rules.update({k:np.eye(4)[v] for k,v in ids.items()})
    rules["Uniform"]=np.ones((1600,4),float)/4
    table={}
    for rule,weight in rules.items():
        assert np.allclose(weight.sum(1),1) and weight.min()>=0
        vals={}
        for label,t in y.items():
            g=np.sum(t*weight,axis=1).reshape(200,8)
            vals[label]=g.mean(1)
            vals[label+"_all"]=np.prod(g,axis=1)
        table[rule]=vals
    t=y["pixel"].max(1).reshape(200,8)
    table["Ceiling"]=dict(pixel=t.mean(1),pixel_all=t.min(1))
    for name,b in [("Valid","Uniform"),("Plurality","Valid"),("Vote","Plurality"),("Vote","Uniform"),
                   ("Descending","Position"),("Longitude","Name")]:
        table[name+"-"+b]={k:v-table[b][k] for k,v in table[name].items()}
    for f in table["Vote-Uniform"]:
        assert np.allclose(sum(table[k][f] for k in ("Valid-Uniform","Plurality-Valid","Vote-Plurality")),table["Vote-Uniform"][f])
    assert np.all(table["Ceiling"]["pixel_all"]>=table["Plurality"]["pixel_all"])
    return table
def test():
    assert np.array_equal(weights(("","a","b",""))[2],[0,.5,.5,0])
    assert np.array_equal(weights(("b","a","b","a"))[2],[.25]*4)
    assert np.array_equal(weights(("","a","b","a"))[2],[0,.5,0,.5])
    assert np.array_equal(weights(("","","",""))[2],[1,0,0,0])
    assert np.all(weights(("x","y","z","y"))[0]==[0,1,0,0])
def main():
    ref=read(REF);source=ref["results"]["1138"]
    pins=c.pins([HERE,DOC,REF,u.HERE,u.DOC,d.OUT,d.SCRIPT,origin.HERE,Path(p.__file__),Path(st.__file__)])
    task,_=d.checked();keys=[x["key"] for x in task["Dual"]]
    prompts,routes=verify(task)
    assert prompts==ref["tests"]["1138"]
    out={}
    for i,m in enumerate(source["students"]):
        for arm in "EOA":
            u0=read(u.OLD[1138])["checks"][m]["arms"][arm]
            assert u0["gpu"]==source["checks"][m][arm]["gpu"]
            panels=u.validated(1138,m,"Named"+arm,pins,u0,prompts)
            table=compute(panels,routes)
            for key,row in table.items():
                if key in ("Name","Position","Vote","Uniform"):
                    for j,v in row.items():
                        if key=="Uniform" and j.endswith("_all"):continue
                        name=key if key!="Uniform" else "Original"
                        assert np.isclose(100*v.mean(),source["report"][arm]["levels"][name+"_"+j]["by_fit"][i],atol=5.1e-6,rtol=0)
                out.setdefault(arm,{}).setdefault(key,[]).append(row)
        print(m,"all checks passed",flush=True)
    pins.update(c.pins([u.OLD[1138]]))
    report={arm:{k:p.batch(keys,np.ones(200,bool),p.combine(v),seed=11462026) for k,v in group.items()} for arm,group in out.items()}
    st.export(c.P/"1146"/"ties.json",dict(job=os.environ["SLURM_JOB_ID"],pins=pins,students=source["students"],report=report))
if __name__=="__main__":
    test()
    if sys.argv[1]=="main":main()
    else:assert sys.argv[1]=="test"

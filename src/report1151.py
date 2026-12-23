"""Check the second-generation order edits and the four contrasts, conditional on the directed pairs."""
from pathlib import Path
import os,sys
import numpy as np
import reorder1151 as f
from reorder1151 import N,FLIPS,c,v,l,st,p,d,q,ROOT,sha,read,hx,MODELS,SEED,origin,receipt
import report1142 as old
from report1142 import earlier,samples
HERE=Path(__file__).resolve()
W=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])
assert np.array_equal(W@W.T,4*np.eye(4))
assert list(FLIPS)==["Once","Old","New","Both"]
KEYS=("Average","OldEffect","NewEffect","Relation")

def audit(n,m,a,mem,pins,common):
    rule,t,h=a.split("_")
    task,ref,pair,manifest,sig=f.context(n,m,SEED,a)
    if not mem:
        tk=q.r.CachedSize(c.get_tokenizer(m))
        args=(pair["E"]["design"],manifest["stream"])
        base=f.base.bank(tk,task,True,*args)
        for name in list(FLIPS)[1:]:
            mem[name]=f.bank(tk,task,*args,name,base)
        inputs,ptr,tests=f.f.prompts(tk,task,"Named")
        mem.update(evaluation=hx(inputs),ptr=ptr,tests=tests)
    rows,info=f.assign(m,a,pair,manifest,sig,mem[rule])
    info.update(tests=mem["tests"],eval=mem["evaluation"],ptr=hx(mem["ptr"]))
    z=st.check(n,m,SEED,a,pins)
    proof=read(c.dest(n,m,SEED,a)/"checked.json")
    out=c.folder(n,m,SEED,a,proof["gpu"]);seal=read(out/"sealed.json")
    assert proof["sealed"]==sha(out/"sealed.json") and proof["gpu"]==seal["job"]
    assert seal["sig"]==sig and seal["hashes"]==origin.base.assets(out)
    assert proof["registration"]==c.pins([receipt.HERE,receipt.DOC])
    log=out/("executed_"+proof["cpu"]+".json")
    assert proof["executed"]==c.pins([log])==z["executed"]
    pins.update(sig["files"]);pins.update(seal["hashes"]);pins.update(proof["registration"]);pins.update(c.pins([out/"sealed.json",log]))
    assert seal["details"]==z["details"]==info and seal["steps"]==z["steps"]==hx(rows)
    l.checkbill(seal["bill"],rows)
    assert z["padded"]==seal["bill"]["padded"]
    assert z["trained"]==seal["trained"] and z["initial"]==seal["initial"]==sig["initial"]
    assert read(out/"environment.json")["device"]==sig["device"]
    fixed=dict(padded=z["padded"],initial=z["initial"],physical=info["physical"],evaluation=info["eval"],
             indices=info["ptr"],cost={k:info["cost"][k] for k in ("steps","n","inp","out")},device=sig["device"])
    for k,val in fixed.items():
        if k=="physical":assert common.setdefault(rule,val)==val
        else:assert val==sig["common"][k]
    original=read(v.FIVE)["checks"][m]["common"]
    for k in ("evaluation","indices","initial"):assert fixed[k]==original[k]
    assert mem["tests"]==original["prompts"] and mem["ptr"]==read(out/"pointers.json")
    raw=read(out/"predictions.json");images=read(log)
    assert len(raw)==6400 and len(images)==z["calls"]
    assert set(images)=={tx for x in z["panels"].values() for tx in x["transactions"] if tx}
    for k,x in z["panels"].items():
        assert x["outputs"]==hx([raw[i] for i in mem["ptr"][k]])
        seq=x["transactions"];assert len(seq)==1600
        assert list(map(bool,seq))==np.asarray(x["grades"]["valid"]).ravel().tolist()
        assert [bool(t and images[t]["foreground"]) for t in seq]==np.asarray(x["grades"]["nonempty"]).ravel().tolist()
    record=dict(gpu=proof["gpu"],cpu=proof["cpu"],steps=z["steps"],trained=z["trained"],cost=info["cost"],
                 answers=info["answers"],retained=info["retained"],would_fail=info["would_fail"],physical=info["physical"],seconds=z["seconds"],train=z["train"])
    return earlier.r.matrices(z["panels"]),record

def combine(data,pairs,keys):
    # Stack directed pairs before resampling. The same draws apply to all estimates.
    table={label:{k:samples.combine([data[k][pair][label] for pair in pairs]) for k in FLIPS}
                 for label in ("interaction","E","O")}
    def summarize(block):
        return samples.batch(keys,np.ones(200,bool),block,seed=11422026)
    levels={rule:{a:summarize(table[a][rule]) for a in table} for rule in FLIPS}
    parts={a:{} for a in KEYS}
    for metric in table["interaction"]["Once"]:
        x=np.stack([table["interaction"][k][metric] for k in FLIPS])
        assert x.shape==(4,len(pairs),200)
        y=np.einsum("ij,jkl->ikl",W,x)/4.
        assert np.allclose(np.einsum("ji,jkl->ikl",W,y),x)
        for k,row in zip(KEYS,y,strict=True):parts[k][metric]=row
    decomposition={a:summarize(parts[a]) for a in KEYS}
    score=decomposition["Relation"]["levels"]["pixel"]
    flips={k:levels[k]["interaction"]["levels"]["pixel"]["mean"] for k in FLIPS}
    return dict(pairs=list(map(list,pairs)),results=levels,components=decomposition,
        primary=score["mean"]>=5 and (np.array(score["by_fit"])>0).sum()>=8,
        signs={k:w<=-5 if k!="Both" else w>=5 for k,w in flips.items() if k!="Once"})

def main():
    prior=read(f.REF)
    pins=c.pins([HERE,f.HERE,f.DOC,f.REF,f.base.HERE,old.HERE,p.HERE,p.LOCK,v.HERE,v.FIVE,earlier.HERE,
                 earlier.r.HERE,Path(samples.__file__),Path(st.__file__)])
    for k,z in prior["pins"].items():
        assert pins.setdefault(k,z)==z and sha(ROOT/k)==z,k
    task,_=d.checked()
    keys=[x["key"] for x in task["Dual"]]
    data={a:{} for a in FLIPS};checks={};disagree={}
    for m in MODELS:
        before={};beforefixed={};mem={};common={};records={}
        for t,j in v.ADJ:
            if j!=m:continue
            records[t]={}
            for rule in FLIPS:
                arms={};checks0={}
                for h in "EO":
                    a=rule+"_"+t+"_"+h
                    ref=prior["checks"][m]["arms"][t][h]
                    if rule=="Once":
                        arms[h],rec=old.audit(1142,m,a,before,pins,beforefixed)
                        assert rec==ref
                    else:
                        arms[h],rec=audit(N,m,a,mem,pins,common)
                        assert ref["steps"]!=rec["steps"] and ref["gpu"]!=rec["gpu"]
                        assert ref["answers"]==rec["answers"] and ref["cost"]==rec["cost"]
                        assert disagree.setdefault(t,{}).setdefault(rule,{}).setdefault(h,rec["would_fail"])==rec["would_fail"]
                        assert 0<=rec["would_fail"]<=ref["cost"]["nonzero"]
                    checks0[h]=rec
                records[t][rule]=checks0
                data[rule][t,m]=old.stats(arms)
            print(t,m,*[round(100*data[k][t,m]["interaction"]["pixel"].mean(),2) for k in FLIPS],flush=True)
        assert len(set(common.values())|{beforefixed["physical"]})==4
        assert beforefixed==prior["checks"][m]["common"]
        checks[m]=dict(original=beforefixed,physical=common,arms=records)
    assert all(set(x)==set(v.ADJ) for x in data.values())
    report=combine(data,v.ADJ,keys)
    assert report["pairs"]==prior["totals"]["adjacent"]["pairs"]
    assert report["results"]["Once"]==prior["totals"]["adjacent"]["report"]
    report["primary"]=bool(report["primary"])
    print(report["components"]["Relation"]["levels"]["pixel"],flush=True)
    st.export(c.P/"1151/summary.json",dict(job=os.environ["SLURM_JOB_ID"],pins=pins,checks=checks,
                would_fail=disagree,**report))
def test():
    data={}
    for k,sign in zip(FLIPS,[1,-1,-1,1],strict=True):
        odd=np.array([[p.odd(j*4+t) for j in range(4)] for t in range(4)])
        arms={}
        for h in "EO":
            yes=odd^(h=="E")^(sign<0)
            y=np.broadcast_to(yes[None,:,None,:],(200,4,2,4)).astype(float)
            arms[h]=dict(pixel=y,other_pixel=1-y,valid=np.ones_like(y))
        data[k]={pair:old.stats(arms) for pair in v.ADJ}
    result=combine(data,v.ADJ,list(range(200)))
    assert result["primary"] and all(result["signs"].values())
    for k,z in result["components"].items():
        assert z["levels"]["pixel"]["mean"]==(100 if k=="Relation" else 0)
    print("synthetic flip and direction checks passed")
if __name__=="__main__":
    {"test":test,"report":main}[sys.argv[1]]()


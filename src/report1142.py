"""Trace a randomized wording treatment through identical attempts and different approved subsets."""
import os,sys
from pathlib import Path
import numpy as np
import learn1142 as f
import report1137 as earlier
from learn1142 import v,c,d,q,p,l,st,MODELS,ORDERS,SEED,ROOT,origin,sha,hx,read,receipt
import cxpanel as samples
HERE=Path(__file__).resolve()
def audit(n,m,a,mem,pins,common):
    task,ref,pair,manifest,sig=f.context(n,m,SEED,a)
    if not mem:
        tk=q.r.CachedSize(c.get_tokenizer(m))
        mem["bank"]=f.bank(tk,task,n==1142,pair["E"]["design"],manifest["stream"])
        inputs,ptr,tests=f.f.prompts(tk,task,"Named")
        mem.update(evaluation=hx(inputs),ptr=ptr,tests=tests)
    rows,info=f.assign(m,a,pair,manifest,mem["bank"])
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
    for k,val in fixed.items():assert common.setdefault(k,val)==val
    original=read(v.FIVE)["checks"][m]["common"]
    for k in ("evaluation","indices","initial"):assert common[k]==original[k]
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
                 answers=info["answers"],retained=info["retained"],seconds=z["seconds"],train=z["train"])
    return earlier.r.matrices(z["panels"]),record
def stats(arms):
    panels={a:earlier.parity(row) for a,row in arms.items()}
    diff=earlier.contrast(panels["E"],panels["O"])
    effects={}
    for k in arms["E"]:
        effects[k+"_even"]=diff[k+"_even"]
        effects[k+"_odd"]=-diff[k+"_odd"]
        effects[k]=(effects[k+"_even"]+effects[k+"_odd"])/2
    for a in "EO":
        panels[a]={k:values for k,values in panels[a].items()
                   if k in ("pixel","other_pixel","valid","all32","nonempty","pixel_change","pixel_match") or k.endswith(("_even","_odd"))}
    return {**panels,"interaction":effects}
def groups(pairs):
    return {"all":pairs,"cross":[pair for pair in pairs if v.across(*pair)],"adjacent":[pair for pair in pairs if pair in v.ADJ]}
def report(data,keys,pairs):
    out={}
    for group,examples in groups(pairs).items():
        sub={}
        for label in ("E","O","interaction"):
            merged=samples.combine([data[pair][label] for pair in examples])
            sub[label]=samples.batch(keys,np.ones(200,bool),merged,seed=11422026)
        gap=sub["interaction"]["levels"]["pixel"]
        by_fit=np.array(gap["by_fit"])
        means={who:{m:float(np.mean([x for pair,x in zip(examples,by_fit,strict=True) if m==pair[j]])) for m in MODELS}
               for j,who in enumerate(("source","recipient"))}
        if group!="cross":assert all(np.isclose(np.mean(list(x.values())),gap["mean"],atol=.00002) for x in means.values())
        out[group]=dict(pairs=[list(pair) for pair in examples],means=means,report=sub,positives=int((by_fit>0).sum()))
    return out
def main(rule):
    assert rule in p.RULES
    n=1142 if rule=="Once" else 1143
    pairs=v.PAIRS if n==1142 else v.ADJ
    pins=c.pins([HERE,p.HERE,p.LOCK,v.HERE,v.FIVE,f.HERE,earlier.HERE,earlier.r.HERE,Path(samples.__file__),Path(st.__file__)])
    ledger=read(p.LOCK)
    for k,val in ledger["pins"].items():
        assert pins.setdefault(k,val)==val and sha(ROOT/k)==val,k
    task,ref=d.checked()
    keys=[x["key"] for x in task["Dual"]]
    data={};checks={}
    for m in MODELS:
        mem={};common={};records={}
        for t,j in pairs:
            if j!=m:continue
            arms={};details={}
            for h in "EO":
                a=rule+"_"+t+"_"+h
                arms[h],details[h]=audit(n,m,a,mem,pins,common)
                bill=details[h]["cost"]
                planned=ledger["plan"][t][rule]["arms"][h]
                assert bill["nonzero"]==planned["credited"] and np.isclose(bill["mass"],planned["mass"])
                assert details[h]["answers"]==planned["answer_identity"]
            if rule=="Unit":assert details["E"]["answers"]==details["O"]["answers"]
            records[t]=details
            data[t,m]=stats(arms)
            print(t,m,round(100*data[t,m]["interaction"]["pixel"].mean(),3),flush=True)
        checks[m]=dict(common=common,arms=records)
    assert set(data)==set(pairs)
    totals=report(data,keys,pairs)
    print("primary",totals["all"]["report"]["interaction"]["levels"]["pixel"],flush=True)
    st.export(c.P/str(n)/(rule.lower()+".json"),dict(rule=rule,job=os.environ["SLURM_JOB_ID"],checks=checks,pins=pins,totals=totals))
def test():
    odd=np.array([[p.odd(j*4+k) for j in range(4)] for k in range(4)])
    data={}
    for h in "EO":
        good=np.broadcast_to((odd if h=="O" else ~odd)[None,:,None,:],(200,4,2,4))
        data[h]=dict(pixel=good.astype(float),other_pixel=(~good).astype(float),valid=np.ones_like(good,float))
    y=stats(data)
    assert np.all(y["interaction"]["pixel"]==1) and np.all(y["interaction"]["other_pixel"]==-1)
    assert np.all(y["interaction"]["valid"]==0)
    for pairs in (v.PAIRS,v.ADJ):
        z=report({pair:y for pair in pairs},list(range(200)),pairs)
        for t in z.values():
            assert t["report"]["interaction"]["levels"]["pixel"]["mean"]==100.
            assert t["positives"]==len(t["pairs"])
    print("passed 1142 and 1143")
if __name__=="__main__":
    if sys.argv[1]=="test":test()
    else:main(sys.argv[1])


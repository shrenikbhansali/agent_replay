"""Cheap invariants of a repeated area before updating or accepting a rendered map."""
import os,sys,sqlite3,itertools
from pathlib import Path
from collections import Counter
import numpy as np
import report1066 as base
from report1066 import c,d,p,st,read,sha,hx,ROOT,server
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1074_pre.md"
GATES=("Foreground","Weak","Bag","Corners","Either","Strong")
def filter_box(old,proposed,foreground,display):
    if proposed is None:return {k:False for k in GATES[:-1]}
    bag=Counter(old)==Counter(proposed)
    corners=Counter(old[:2])==Counter(proposed[:2]) and Counter(old[2:])==Counter(proposed[2:])
    either=old==proposed or [old[1],old[0],old[3],old[2]]==proposed
    ok=foreground and display
    assert either<=corners<=bag
    return dict(Foreground=foreground,Weak=ok,Bag=ok and bag,Corners=ok and corners,Either=ok and either)
def vector(states,panel,task,receipts):
    seq=d.sequence(task,panel);approved=[]
    raw={k:np.array(v).ravel() for k,v in states["grades"].items()}
    assert len(seq)==len(states["transactions"])
    for j,((x,world,cur,prev),token) in enumerate(zip(seq,states["transactions"],strict=True)):
        earlier=d.obj(d.area(x,world),prev,x["old"])
        if token:
            row=receipts[token];v=row["parameters"]
            bbox=[float(val) if "." in val else int(val) for val in v["BBOX"].split(",")]
            opts=dict(BBOX=bbox,WIDTH=int(v["WIDTH"]),HEIGHT=int(v["HEIGHT"]),BGCOLOR=v["BGCOLOR"])
            assert d.valid(opts) and server.signature(cur,opts)==token
            foreground=row["foreground"]>0
            display=d.unpack(opts)==x["new"]
        else:foreground=display=False;bbox=None
        gates=filter_box(earlier["BBOX"],bbox,foreground,display)
        assert gates["Weak"]==raw["weak"][j] and foreground==raw["nonempty"][j]
        gates.update(Strong=bool(raw["exact"][j]))
        passes=[int(gates[k]) for k in GATES];assert passes==sorted(passes,reverse=True)
        approved.append(passes)
    z=np.array(approved,dtype=int).T;correct=raw["exact"];opposite=raw["wrong_visible"]
    n=len(task["Dual" if panel=="Alias" else panel])
    assert z.shape==(len(GATES),n*(8 if panel in ("Dual","Alias") else 4))
    counts={};rates={}
    for k,ok in zip(GATES,z):
        fp=ok*(1-correct);fn=correct*(1-ok);tp=ok*correct;alt=fp*opposite
        assert fn.sum()==0 and np.array_equal(tp,correct) and np.array_equal(tp+fp,ok)
        bad=int(fp.sum())
        counts[k]=dict(n=len(ok),admit=int(ok.sum()),tp=int(tp.sum()),fp=bad,fn=int(fn.sum()),
          opposite=int(alt.sum()),rate=bad/int(ok.sum()) if ok.any() else None,
          same=bool(np.array_equal(ok,correct)),membership=hx(ok.tolist()))
        for field,col in (("admit",ok),("wrong",fp),("opposite",alt)):
            rates[k+"_"+field]=col.reshape(n,-1).mean(1)
        assert (counts[k]["membership"]==hx(correct.tolist()))==counts[k]["same"]
    rates.update(Bag_change=rates["Bag_wrong"]-rates["Weak_wrong"],
                 Either_change=rates["Either_wrong"]-rates["Weak_wrong"])
    return counts,rates
def main(tag,mm,ss,aa):
    models,seeds,arms=[q.split(",") for q in (mm,ss,aa)]
    assert all(v and len(v)==len(set(v)) for v in (models,seeds,arms))
    task,ref=d.checked();src={**base.pins(),**c.pins([HERE,DOC])}
    fits=[];census={};bins={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);bill=census[m+"_"+s]={}
        for a in arms:
            study=1066 if a in ("Matched","Mixed","Cold") else 1067
            z=base.load(study,m,s,a,src)
            receipts=read(ROOT/next(iter(z["executed"])))
            record=bill[a]={}
            for n,tab in z["panels"].items():
                record[n],rates=vector(tab,n,task,receipts)
                bins.setdefault(a,{}).setdefault(n,[]).append(rates)
        print(m,s,{a:{n:j["Either"]["fp"] for n,j in v.items()} for a,v in bill.items()},flush=True)
    report={}
    for a,tables in bins.items():
        panel=report[a]={}
        for name,entries in tables.items():
            xs=task["Dual" if name=="Alias" else name]
            keys=[x["key"] for x in xs]
            panel[name]=p.batch(keys,np.ones(len(keys),bool),p.combine(entries),seed=10742026)
    st.export(st.RESULTS/"1074"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,arms=arms,report=report,census=census))
if __name__=="__main__":main(*sys.argv[1:])

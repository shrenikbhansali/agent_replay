"""Measure pre-update warning signs using one historical attempt per request."""
import os,sys,sqlite3,itertools
from pathlib import Path
import numpy as np
import exchange1030 as lit
from exchange1030 import ROOT,registry,c,l,v,p,q,f,hx,sha,read,CAP,dump,parse
import cxstats as st
DOC=ROOT/"notes/1051_pre.md"
BASE=[(m,"94301") for m in ("o37","gr8","olmo7","phi14","olmo13","ms24")]+[(m,"94302") for m in ("o37","gr8","olmo7")]
FUTURE=[(m,"94302") for m in ("olmo13","phi14","ms24","o332")]+[(m,"94303") for m in ("o37","gr8","olmo7","olmo13","phi14","ms24","o332")]
OUT=st.RESULTS/"1051"
def feature(m,s):
    assert (m,s) in BASE+FUTURE
    if (m,s) in FUTURE:assert all(not c.dest(1030,m,s,a).exists() for a in ("One_Block","One_Replay"))
    b,w,book,folder,proof,sig=f.verified(m,s)
    src={**sig["files"],**c.pins([*proof,Path(__file__),Path(lit.__file__),lit.DOC,Path(registry.__file__),
                            registry.DOC,Path(f.__file__),f.DOC,Path(st.__file__),DOC])}
    tk=q.r.CachedSize(c.get_tokenizer(m))
    spans=registry.layout(b,s,"One")
    chosen=[y["idx"] for y in spans]
    assert len(chosen)==733 and all(k//4==j for j,k in enumerate(chosen))
    grid=read(folder/"generations.json")
    outputs=[grid[idx] for idx in chosen]
    del grid
    meta=st.check(1000,m,s,"Grid",src)["tables"]["One"]
    assert hx(chosen)==meta["indices"] and sum(map(len,outputs))==meta["outputs"]
    books=[b["books"]["0"],book]
    maps=[{u["action"]:u for u in t.values()} for t in books]
    assert not maps[0].keys()&maps[1].keys() and len(maps[0])==len(maps[1])==23
    aligned=[];approved=[];ind=[];op=[];complete=[];rejected=[];demo=[]
    for j,(x,entry,y) in enumerate(zip(b["wave1"],spans,outputs,strict=True)):
        i=entry["menu"];k=entry["lang"]
        assert chosen[j]==4*j+2*i+k and x["key"]==entry["key"]
        aligned.append(i==k)
        status=l.answer(tk,y,cap=CAP)
        name,args=parse(status)
        truth=v.shift(x,books[i]);other=v.shift(x,books[k])
        ok=bool(name==truth["action"] and args is not None and dump(args)==dump(truth["args"]))
        assert int(ok)==meta["grades"][j][2*i+k] and sum(meta["grades"][j])==int(ok)
        approved.append(ok)
        if i==k:continue
        docs=p.retrieval(b,x,4)
        assert tuple(u["key"] for u in docs)==entry["docs"]
        examples={books[k][doc["action"]]["action"] for doc in docs}
        assert examples<=maps[k].keys()
        op.append(name in maps[k] and name not in maps[i])
        demo.append(name in examples and name not in maps[i])
        complete.append(bool(name==other["action"] and args is not None and dump(args)==dump(other["args"])))
        ind.append(name==other["action"])
        spec=maps[i].get(name)
        good=False
        if spec is not None and args is not None:
            fields=set(spec["fields"].values())
            required={spec["fields"][key] for key in spec["required"]}
            good=required<=set(args)<=fields and all(isinstance(v0,str) for v0 in args.values())
        assert not ok or good
        rejected.append(not good)
    aligned=np.array(aligned);approved=np.array(approved)
    assert len(op)==len(demo)==len(rejected)==len(ind)==len(complete)==(~aligned).sum()
    assert sum(complete)<=sum(ind)<=sum(op)<=sum(rejected)
    assert sum(demo)<=sum(op) and approved.sum()==meta["accepted"]
    selected=registry.census(spans,approved.astype(int).tolist(),s)
    donor=selected["Block"]["items"]/selected["total"]
    record=dict(Old=float(np.mean(op)),Shown=float(np.mean(demo)),PriorGold=float(np.mean(ind)),
           Alternative=float(np.mean(complete)),Invalid=float(np.mean(rejected)),Donor=donor,
           Excess=float(aligned[approved].mean()-aligned.mean()),ApprovalGap=float(approved[aligned].mean()-approved[~aligned].mean()),
           Rate=float(approved.mean()),Exposed=donor*float(np.mean(op)))
    obs=dict(mismatch=len(op),accepted=meta["accepted"],out=hx(outputs),approvals=hx(approved.astype(int).tolist()),
             selected=hx(spans),chosen=hx(chosen),alt_names=hx(op),demos=hx(demo))
    print(m,s,record,flush=True)
    st.export(OUT/"inputs"/f"{m}_{s}.json",dict(job=os.environ["SLURM_JOB_ID"],model=m,seed=s,pins=src,rates=record,
                   inputs=obs,counts=selected))
if __name__=="__main__":feature(*sys.argv[1:])


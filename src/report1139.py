"""Score a pair of uncurated approval logs on the teacher disagreement populations."""
from pathlib import Path
import os,sys,sqlite3
import numpy as np
import plain1139 as f
import report1128 as r
import align1136 as residual
from report1128 import c,l,q,d,read,sha,hx,st,SEED,ORDERS,TEACHERS,ROOT,origin,receipt,p
from report1128 import matrices,features
HERE=Path(__file__).resolve()
def learner(m,policy,pins,protocol):
    fixed={};info={};rows={};records={}
    for teacher in TEACHERS:
        a=policy+teacher
        task,ref,tables,sig=f.context(m,SEED,a)
        if not records:
            tk=q.r.CachedSize(c.get_tokenizer(m))
            plan=read(f.LOCK)["plan"];assert hx(plan)==sig["plan"]
            bank=f.bank(tk,task,tables,plan)
            ids,ptr,meta=f.u.prompts(tk,task)
            assert protocol=={k:x["prompts"] for k,x in meta.items()}
        rows0,details=f.assign(bank,tables,plan,a)
        details.update(tests=meta,eval=hx(ids),ptr=hx(ptr))
        z=st.check(1139,m,SEED,a,pins)
        proof=read(c.dest(1139,m,SEED,a)/"checked.json");folder=c.folder(1139,m,SEED,a,proof["gpu"])
        seal=read(folder/"sealed.json")
        assert proof["sealed"]==sha(folder/"sealed.json") and proof["gpu"]==seal["job"]
        assert seal["sig"]==sig and seal["hashes"]==origin.base.assets(folder)
        assert proof["registration"]==c.pins([receipt.HERE,receipt.DOC])
        log=folder/("executed_"+proof["cpu"]+".json")
        assert proof["executed"]==c.pins([log])==z["executed"]
        pins.update(sig["files"]);pins.update(seal["hashes"]);pins.update(proof["registration"])
        pins.update(c.pins([folder/"sealed.json",log]))
        assert seal["details"]==z["details"]==details and seal["steps"]==z["steps"]==hx(rows0)
        l.checkbill(seal["bill"],rows0)
        assert z["padded"]==seal["bill"]["padded"]
        for k in ("initial","trained"):assert z[k]==seal[k]
        for k,v in dict(initial=z["initial"],padded=z["padded"],design=details["physical"],cost={k:details["cost"][k] for k in ("steps","n","inp","out")},
                        evaluation=details["eval"],prompts=meta,indices=hx(ptr)).items():
            assert fixed.setdefault(k,v)==v
        assert ptr==read(folder/"pointers.json")
        preds=read(folder/"predictions.json");images=read(log)
        assert len(preds)==6400 and len(images)==z["calls"]
        assert set(images)=={i for panel in z["panels"].values() for i in panel["transactions"] if i}
        for k,panel in z["panels"].items():
            assert panel["outputs"]==hx([preds[i] for i in ptr[k]])
            seq=panel["transactions"]
            assert len(seq)==1600 and list(map(bool,seq))==np.asarray(panel["grades"]["valid"]).ravel().tolist()
            assert [bool(x and images[x]["foreground"]) for x in seq]==np.asarray(panel["grades"]["nonempty"]).ravel().tolist()
        records[teacher]=dict(gpu=proof["gpu"],cpu=proof["cpu"],steps=z["steps"],
                trained=z["trained"],cost=details["cost"],retained=details["retained"],masses=details["masses"],
                device=read(folder/"environment.json")["device"])
        rows[teacher]=matrices(z["panels"])
        info[teacher]=features(rows[teacher])
    assert records["O"]["steps"]!=records["M"]["steps"] and records["O"]["retained"]!=records["M"]["retained"]
    assert records["O"]["device"]==records["M"]["device"]
    if policy=="Unit":assert records["M"]["masses"]==records["O"]["masses"]
    info["M-O"]={k:v-info["O"][k] for k,v in info["M"].items()}
    return rows,info,dict(common=fixed,arms=records)
def main(rule,tag,mm):
    ms=mm.split(",")
    assert rule in f.RULES and len(set(ms))==len(ms) and set(ms)<=set(f.u.STUDENTS)
    original=c.P/"1128/primary.json";z=read(original)
    assert all(sha(ROOT/k)==v for k,v in z["pins"].items())
    pins=c.pins([HERE,f.HERE,f.LOCK,f.DOC,original,r.HERE,residual.HERE,Path(p.__file__),Path(st.__file__)])
    pins.update(z["pins"])
    tb,history,meta=r.teachers(pins)
    assert history==z["teachers"]
    task,_=d.checked();units=[t["key"] for t in task["Dual"]]
    edits=[t["edit"] for t in task["Dual"]]
    assert len(set(units))==200 and len(set(edits))==4
    masks=r.strata(tb)
    items=[];checks={};cols={}
    for m in ms:
        data,info,checks[m]=learner(m,rule,pins,meta)
        items.append(data)
        for k,v in info.items():cols.setdefault(k,[]).append(v)
        expected=z["checks"][m]["common"]
        for k in ("initial","evaluation","prompts","indices"):
            assert checks[m]["common"][k]==expected[k]
        print(m,[round(x["pixel"].mean()*100,3) for x in data.values()],flush=True)
    report={k:p.batch(units,np.ones(200,bool),p.combine(v),seed=11282026) for k,v in cols.items()}
    tests={k:r.score(mask,items) for k,mask in masks.items()}
    for key,cond in tests.items():assert cond["counts"]==z["conditions"][key]["counts"]
    align={}
    for k in ("other_pixel","pixel"):
        vals=np.stack([v["M"][k]-v["O"][k] for v in items]).reshape(len(ms),200,32)
        align[k]=residual.analyze(masks["behavior"],vals,edits)
        assert np.isclose(align[k]["balanced"]["observed"],tests["behavior"]["results"][k]["balanced"]["mean"])
    st.export(c.P/"1139"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=pins,policy=rule,students=ms,
                   teachers=history,reference=z["reference"],checks=checks,report=report,conditions=tests,alignment=align))
if __name__=="__main__":
    if sys.argv[1]=="test":
        r.test();residual.test()
        z=read(f.LOCK)["plan"]["rules"]
        assert all(len(v["by_teacher"]["M"]["weights"])==512 for v in z.values())
        assert z["Once"]["both"]+z["Once"]["decisions"]+z["Once"]["neither"]==512
        print("1139 passed")
    else:main(*sys.argv[1:])

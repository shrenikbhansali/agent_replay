"""Post-review correctness checks on five unchanged LLMRouterBench rosters."""
import json,os
from dataclasses import replace
from pathlib import Path
import numpy as np
from rank2 import five_encode as e, five_score as f, admission_five as study
from rank2 import identity_rbench as rb, discrimination as d, expansion as ex
from rank2.decision import save


TAGS=sorted(e.d.MODELS)
REF=ex.DIR/"admission_five.json"


def pins():
    assert __debug__ and tuple(ex.PRIMARY)==e.TASKS
    paths=[Path(__file__),Path(f.__file__),Path(e.__file__),Path(study.__file__),REF,e.PLAN]
    for tag in TAGS:
        paths.append(e.manifest(tag))
        paths.extend(f.report(tag,k) for k in e.TASKS)
    return dict(**study.provenance(),**{str(p.resolve().relative_to(ex.ROOT)):ex.sha(p) for p in paths})


def aligned(a,b,task,systems):
    bank,_=rb.enrollment()
    assert a.systems==b.systems==systems==bank["suites"][task]["systems"]
    idx,g,_=rb.ids(bank,task)
    keep={}
    for side,u in [("select",a),("assess",b)]:
        use=np.array([i for i,z in enumerate(g) if rb.part(z)==side],int)
        assert u.ids.tolist()==[rb.hid(task+"/"+str(idx[i])) for i in use]
        assert u.groups.tolist()==["rbench:"+g[i] for i in use]
        keep[side]=use
    assert np.array_equal(np.sort(np.r_[keep["select"],keep["assess"]]),np.arange(len(g)))
    raw,lengths,meta=[],[],{}
    for tag in TAGS:
        v=f.verified(tag,task)
        x,z=e.load(tag,task)
        assert v.shape==(len(g),len(systems),2) and np.all(np.isfinite(v))
        raw.append(v[:,:,0].astype(float))
        lengths.append(x["raw"].astype(int))
        vals=v[keep["assess"],:,1]
        meta[tag]=dict(mass=float(vals.mean()),median=float(np.median(vals)),
                       below_half=int((vals<.5).sum()),slots=vals.size,
                       clipping=z["tasks"][task]["token"]["truncated"])
    scores=np.stack(raw,axis=2)
    fit=(np.stack(lengths)<=(e.d.CAP)).all(axis=(0,2))
    def convert(table,ix):
        return replace(table,scores=scores[ix],judges=TAGS)
    return convert(a,keep["select"]),convert(b,keep["assess"]),fit[keep["assess"]],meta


def clipped(a,b,mask,seq,choice,base):
    """Common full-input subset. Use the original history and the original order."""
    if len(set(b.groups[mask]))<2:
        return None
    short=b.subset(mask)
    panel=d.Panel(seq,short.y,base.view(short,short.w))
    cases={}
    for j,tag in enumerate(a.judges):
        meta,adjusted=d.info(a,b,j)
        for name,score in [("raw",b.scores[:,:,j]),("adjusted",adjusted)]:
            v,_=panel.analyze(score[mask])
            cases[tag+"/"+name]=v
    out=dict(panel.base)
    for name in ("raw","adjusted"):
        for tag in a.judges:
            out.update({tag+"/"+name+"/"+k:v for k,v in cases[tag+"/"+name].items()})
        for label,z in [("mean",d.mean([cases[tag+"/"+name] for tag in a.judges])),
                        ("Pair",cases[choice["Pair"]+"/"+name]),("Full",cases[choice["Full"]+"/"+name])]:
            out.update({label+"/"+name+"/"+k:v for k,v in z.items()})
    return dict(n=len(short.w),groups=len(set(short.groups)),statistics=d.summarize(out))


def check_original(calculated,reference):
    for name,stats in reference.items():
        obs=calculated[name]
        assert abs(obs["estimate"]-stats["estimate"])<1.e-8,name
        assert max(abs(np.subtract(obs["ci"],stats["ci"])))<1.e-7,name


def evaluate(a,b,da,db,base,ref,old,mask):
    assert a.ids.tolist()==da.ids.tolist() and b.ids.tolist()==db.ids.tolist()
    seq=ex.order(a)
    assert np.array_equal(seq,ex.order(da))
    raw,x=study.panel(a,b,seq,base,ref,old)
    report,record=study.panel(da,db,seq,base)
    assert raw["order"]==report["order"] and raw["systems"]==report["systems"]
    assert raw["assessment_em"]==report["assessment_em"] and raw["history_em"]==report["history_em"]
    for key in ("H","uniform_A","uniform_S","uniform_D"):
        assert np.array_equal(record[key],x[key])
    for k in ("Pair","Full","mean"):
        for param in ("raw","adjusted"):
            for label in ("A","S","R","G","D"):
                for field in ("value","identity","signal","vs_H"):
                    code=k+"/"+param+"/"+label+"/"+field
                    record["direct-rm/"+code]=record[code]-x[code]
    report["statistics"]=d.summarize(record)
    report["no_clipping"]=clipped(da,db,mask,seq,report["choices"],base)
    return report,record,raw


def main():
    p=pins()
    tables,systems,old,base=study.data()
    identity=json.loads(REF.read_bytes())
    ref=json.loads(study.REF.read_bytes())
    panels={}
    records={}
    for task in e.TASKS:
        a,b=tables[task]
        da,db,fit,metadata=aligned(a,b,task,systems)
        report,record,prior=evaluate(a,b,da,db,base,ref["panels"][task],old[a.name],fit)
        check_original(prior["statistics"],identity["panels"][task]["statistics"])
        report["verdict"]=metadata
        panels[task]=report
        records[task]=record
        print("checked",task,report["choices"],flush=True)
    summary={}
    for scope,tasks in [("five",ex.PRIMARY),("three",ex.CLEAN)]:
        stats=d.summarize(d.mean([records[k] for k in tasks]))
        summary[scope]=stats
        for j in TAGS+["Pair","mean","Full"]:
            for path in ("raw","adjusted"):
                for key in ("S","A","R","D","G"):
                    token=j+"/"+path+"/"+key+"/value"
                    if j in ("Pair","Full","mean"):
                        before=identity["summary"][scope][token]["estimate"]
                        assert abs(stats[token]["estimate"]-stats["direct-rm/"+token]["estimate"]-before)<1.e-8
    assert p==pins()
    save(Path(os.environ["RANK_PRIVATE"])/"five_assessment.json",
         dict(job=os.environ["SLURM_JOB_ID"],pins=p,seed=ex.SEED,draws=ex.DRAWS,
              panels=panels,summary=summary))
    print("PASS",summary["five"]["mean/raw/D/value"],summary["five"]["mean/raw/G/value"])


if __name__=="__main__":
    main()

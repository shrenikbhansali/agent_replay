"""Historical fit and two separated assessment jobs for the new direct controls.

Usage: python3 -B -m rank2.solve_trial {nq,span} {fit,assess,echo}
"""
import json
import os
from pathlib import Path
import sys

import numpy as np
import scipy

from rank2 import solve_archive as a, solve_decision as d, solve_cost
from rank2.solve_archive import SIZES,ROOT,REG,DIR,sha,TAGS
from rank2 import solve_generate as new


def seal(task):
    assert task in SIZES
    return REG/f"rank2_solve_{task}.json"


def result(task,mode):
    assert mode in ("assess","echo") and task in SIZES
    return DIR/f"solve_{task}_{mode}.json"


def pins(task):
    assert __debug__ and task in SIZES
    files=[REG/("rank2_"+key+".md") for key in ("recognition","echo","solve")]
    for tag in TAGS:
        files.extend([new.report(task,tag),new.inp.path(task,tag),new.m.path(tag)])
    modules=("solve_archive solve_trial solve_generate solve_inputs solve_cost solve_decision echo "
             "recognition veto_nq helm_controls hotpot_stats hotpot_generate hotpot_inputs hotpot_models")
    if task=="nq":
        modules+=" solve_nq_grade helm_panel nq_calibrate bag_compare"
        files+=[a.NQ_CHECK,DIR/"nq_calibrate.json",*map(lambda k:ROOT/k,a.nq.pins())]
    else:
        modules+=" span_calibrate span_panel span_grade span_metric span_window"
        files+=[a.sp.LOCK,REG/"rank2_span_window.json",REG/a.sq.SEAL,DIR/a.sq.OUT,
                DIR/"check_span_calibrate.json",DIR/"span_assessment.json"]
    files+=[ROOT/"rank2"/(s+".py") for s in modules.split()]
    return {str(v.relative_to(ROOT)):sha(v) for v in files}


def take(side,mask):
    return {k:({tag:x[mask] for tag,x in v.items()} if isinstance(v,dict) else v[mask])
            for k,v in side.items() if k not in ("rows","grades")}


def normalizer(task):
    return a.ng.normalize if task=="nq" else a.sp.metric.normalize


def filtered(picks,keep):
    return {width:{tag:x[keep] for tag,x in row.items()} for width,row in picks.items()}


def domains(task,side):
    subsets={"primary":side["mask"]}
    if task=="nq":
        subsets["uncut"]=side["uncut"]
    else:
        subsets["all"]=np.ones(len(side["groups"]),bool)
        assert side["uncut"].all()
    return subsets


def prepare(task):
    before=pins(task)
    train,test,picks,seq=a.read(task)
    print("solvers and archived choices passed",task,len(seq),flush=True)
    assert pins(task)==before and not set(train["groups"])&set(test["groups"])
    metric=a.PRIMARY[task]
    y=train["grades"][metric]
    normalize=normalizer(task)
    yd=a.grade_direct(task,train)[metric]
    rates=d.reliability(train["groups"],y)
    assert all(u>=v-1e-11 for u,v in zip(rates,rates[1:]))
    receipt=dict(task=task,versions=[np.__version__,scipy.__version__],pins=before,
                 order=seq.tolist(),metric=metric,source_history={k:new.inp.hi.lm.sig(v) for k,v in yd.items()},
                 rates=[str(x) for x in rates],recognition={},cost={},echo={},
                 n_history=len(y),n_assessment=len(test["groups"]))
    bound,echo={},{}
    inputs=solve_cost.data(task,seq)
    for key,keep in domains(task,test).items():
        data=take(test,keep)
        selected=filtered(picks,keep)
        rec=d.proposal(data,selected,"e",normalize)
        bound[key]=rec
        for w in selected:
            for arm in "eq":
                assert np.array_equal(rec.picks[w][arm],selected[w]["max/"+arm])
        receipt["recognition"][key]=rec.receipt
        receipt["cost"][key]=solve_cost.account(inputs,keep,test["groups"],rec)
        if key=="primary":
            for arm in "eq":
                policy=d.echo_fit(train,data,y,yd,arm,normalize,rates)
                echo[arm]=policy
                receipt["echo"][arm]=policy.receipt
    if task=="nq":
        strict=d.proposal(take(test,test["mask"]),picks,"e",str.strip)
        bound["strict"]=strict
        receipt["recognition"]["strict"]=strict.receipt
    assert pins(task)==before
    return receipt,(test,picks,bound,echo)


def _new_grades(task):
    digest=sha(seal(task))
    expected=a._read(seal(task))
    assert expected["pins"]==pins(task) and expected["job"].isdigit()
    report,private=prepare(task)
    assert expected==dict(report,job=expected["job"])
    assert sha(seal(task))==digest
    print("PASS sealed choices",digest,flush=True)
    test,picks,bound,echo=private
    direct=a.grade_direct(task,test)
    fixed=dict(seal=digest,pins=report["pins"],metric=report["metric"],
               computed={metric:{key:new.inp.hi.lm.sig(x) for key,x in cols.items()}
                         for metric,cols in direct.items()})
    return fixed,private,direct


def compare(task,private,direct):
    test,picks,bound,echo=private
    out={}
    for key,keep in domains(task,test).items():
        data=take(test,keep)
        selected=filtered(picks,keep)
        groups=data["groups"]
        k=data["answers"].shape[1]
        table=out[key]=dict(n=len(groups),groups=len(set(groups)),metrics={})
        for metric,grades in direct.items():
            y=test["grades"][metric][keep]
            yd={arm:z[keep] for arm,z in grades.items()}
            norm=str.strip if metric=="exact_match" else normalizer(task)
            main=d.direct_values(data,selected,y,yd,norm)
            stats=d.historical_intervals(main,groups,d.SOLVE)
            row=table["metrics"][metric]=dict(direct=stats)
            if metric=="exact_match" and key!="primary":
                continue
            rec=bound["strict" if metric=="exact_match" else key]
            binary=not metric.startswith("f1")
            excluded=d.recognition.values(rec,y,yd["q"],yd["e"],binary=binary)
            for w in (4,k):
                for arm in "eq":
                    assert np.array_equal(excluded[f"{w}/{arm}"],main[f"{w}/max/{arm}"])
            # Full per-judge output for the interpretable primary contrasts.
            labels=("/nonmatch:","/nonmatch_both_wrong:","/eligible:","/e-upper:","/e-solve_e:")
            kept={name:v for name,v in excluded.items() if ":" not in name or any(k in name for k in labels)}
            row["exclusion"]=d.historical_intervals(kept,groups,d.EXCLUDE)
            weights=d.weights(groups)
            row["conditional"]={str(w):d.recognition.conditional(excluded,w,weights) for w in (4,k)}
            if binary:
                row["joint"]=d.recognition.compatibility(excluded,k,weights)
            print("comparisons",key,metric,len(main),len(kept),flush=True)
    return dict(panels=out,draws=d.DRAWS,seeds=[d.SOLVE,d.EXCLUDE])


def corroborate(task,private,direct):
    test,_,_,echo=private
    m=a.PRIMARY[task]
    keep=test["mask"]
    reports={}
    for arm,policy in echo.items():
        reports[arm]=d.echo.analyze(policy,direct[m][arm][keep],test["grades"][m][keep],
                                    draws=d.DRAWS,seed=d.ECHO)
        print("corroboration",arm,reports[arm]["metrics"]["quota/gain"],flush=True)
    return dict(panels=reports,draws=d.DRAWS,seed=d.ECHO)


def main(task,mode):
    if not __debug__:
        raise RuntimeError("assertions required")
    private=Path(os.environ["RANK_PRIVATE"])
    job=os.environ["SLURM_JOB_ID"]
    if mode=="fit":
        f=seal(task)
        assert not f.exists()
        out,_=prepare(task)
    else:
        f=result(task,mode)
        assert not f.exists()
        header,inputs,grades=_new_grades(task)
        compute=compare if mode=="assess" else corroborate
        out=dict(header,**compute(task,inputs,grades))
        assert sha(seal(task))==header["seal"]
    record=dict(out,job=job)
    target=private/f.name
    assert not target.exists() and pins(task)==record["pins"]
    new.atomic(target,record)
    assert record==a._read(target)
    print("PASS",f.name,sha(target),flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])

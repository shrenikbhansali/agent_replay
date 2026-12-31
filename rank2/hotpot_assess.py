"""Reconstruct the complete lock, then consume the assessment reference projection."""
import json
import os
from pathlib import Path

import numpy as np

from rank2 import hotpot_fit as fit, hotpot_envelope as env
from rank2.hotpot_fit import hc,law,p,d,diag
from rank2.hotpot_stats import DRAWS,Cluster,decisions


def assignment_summary(a,y,cluster):
    rows=law.values(a,y)
    movement=law.decomposition(a,y)
    high=law.hindsight(a,y)
    bound=env.values(a,y)
    price=env.price(a,y)
    for key,z in price.items():
        if key in high:
            for k in ("low","high"):
                assert abs(z["levels"]["common"][k]-high[key][k])<1.e-11
    return dict(outcomes=cluster.stats(rows),movement=cluster.stats(movement),
                envelope=cluster.stats(bound),hindsight=high,price=price)


def lexical(data,cluster,y):
    """Authorized aggregate occurrence after the complete history lock replay."""
    refs=p.grade._project(data["indices"].tolist(),False)
    exact=np.array([p.grade.normalize(a) for a in refs],dtype=object)
    hits=np.array([bool(a) and " "+a+" " in " "+p.grade.normalize(text)+" "
                   for a,text in zip(exact,data["passages"])],float)
    assert len(hits)==len(y["answers"])
    return dict(stats=cluster.stats({"occurs":hits}),
                groups=diag.subsets(data,{"occurs":hits}))


def assess(receipt,private,grades,draws=DRAWS,stability=2048):
    train,test,history,actions=private
    picks,trained,assignment=actions
    assert d.seal(picks)==receipt["actions"] and trained.sha256==receipt["calibration"]["actions"]
    assert receipt["assignment"]==assignment.receipt
    cluster=Cluster(test["groups"])
    seq=np.array(receipt["order"])
    out=dict(n=cluster.n,groups=cluster.g,draws=draws,seed=p.SEED)
    for metric in ("em","f1"):
        y=grades[metric]
        levels=d.levels(picks,y)
        primary=cluster.primary(d.contrast(levels),draws)
        calibrated=hc.values(trained,y["answers"])
        for g in p.MODES:
            for z in p.ARMS:
                for k in ("4","8"):
                    assert np.array_equal(levels[g+z+k],calibrated[g+"/"+k+"/max/"+z])
                    for name in ("full","refit","max"):
                        calibrated[g+"/"+k+"/"+name+"/"+z+"-solve_r"]=(
                            calibrated[g+"/"+k+"/"+name+"/"+z]-levels["solve_r"])
        for name in ("full","refit","max"):
            for width in ("4","8","delta"):
                a=calibrated["c/"+width+"/"+name+"/r"]
                b=calibrated["o/"+width+"/"+name+"/q"]
                calibrated["cr-oq/"+width+"/"+name]=a-b
        out[metric]=dict(levels=cluster.stats(levels),primary=primary,
                         diagnostics=diag.diagnose(test,y,picks,receipt,seq,cluster),
                         calibrated=cluster.stats(calibrated))
    focus=out["em"]["primary"]
    out["tests"]=decisions(focus)
    errors=out["prediction_error"]={}
    for key,z in focus.items():
        a,b=receipt["bounds"][key]
        assert a-1.e-12<=z["mean"]<=b+1.e-12
        errors[key]=dict(history=z["mean"]-receipt["predictions"][key],zero=z["mean"])
    print("finished primary comparisons",flush=True)
    out["assignment"]=assignment_summary(assignment,grades["em"]["answers"],cluster)
    print("assignment certificates passed",flush=True)
    out["order_stability"]=diag.order_stability(train,history,test,grades["em"],stability)
    return out


def main():
    if not __debug__ or p.ASSESS.exists():
        raise RuntimeError("requires assertions, fresh assessment and deployed history lock")
    target=Path(os.environ["RANK_PRIVATE"])/p.ASSESS.name
    digest,signed,private=fit.replay()
    print("sealed actions matched",digest,flush=True)
    test=private[1]
    grades=p.grades(test,False)
    report=assess(signed,private,grades)
    report["lexical"]=lexical(test,Cluster(test["groups"]),grades["em"])
    report.update(job=os.environ["SLURM_JOB_ID"],forecast_sha256=digest,pins=signed["pins"],
                  grades={k:p.inp.lm.sig(d.vector(y)) for k,y in grades.items()})
    assert digest==p.sha(p.LOCK) and p.pins()==report["pins"] and not target.exists()
    p.gen.atomic(target,report)
    assert json.loads(target.read_bytes())==report
    print("PASS",report["tests"],report["em"]["primary"],flush=True)


if __name__=="__main__":
    main()
